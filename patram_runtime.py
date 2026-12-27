"""Batch-one text inference for SchemeSetu's Patram 1.5 HQQ checkpoint.

Only local safetensors and tokenizer data are read. The model's language
stack consumes structured catalogue text directly, so no vision activations
or image tokens are needed. Uses the checkpoint's post-norm, QK norm,
mixed default/YaRN rotary embeddings and up-first gated MLP.
"""
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
import json
import os
import sys
import time

BASE = Path(__file__).resolve().parent
if (BASE / ".cuda" / "torch").exists():
    sys.path.insert(0, str(BASE / ".cuda"))
os.environ.pop("TRANSFORMERS_CACHE", None)
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import torch
import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

FOLDER = BASE / "models/Patram15-HQQ-3bit"
LIMIT = 1280


def kernels(device):
    if device.type != "cuda" or os.getenv("PATRAM_EAGER") == "1":
        return None
    source = (BASE / "patram_hqq.cu").read_text()
    try:
        torch.cuda.init()
        # This header-free NVRTC kernel only needs DLLs included in the wheel.
        # Provide an include root for torch's compiler on toolkit-free machines.
        if sys.platform == "win32":
            os.environ.setdefault("CUDA_HOME", str(Path(torch.__file__).parent))
            import ctypes
            for dll in (Path(torch.__file__).parent/"lib").glob("nvrtc64_*_0.dll"):
                ctypes.CDLL(str(dll))
        return tuple(torch.cuda._compile_kernel(source, k) for k in ("unpack", "project"))
    except Exception as e:
        print("Using PyTorch HQQ operations:", e, file=sys.stderr)
        return None


class Projection:
    """HQQ 3-bit packed weights. Keep FP16 group scales and zeros."""
    def __init__(self, read, key, device, ops, expected):
        self.rows, self.cols = expected
        self.ops = ops
        n = self.rows * self.cols
        if read(key+".shape").tolist() != list(expected):
            raise ValueError(f"Unexpected projection shape for {key}")
        def load(name, dtype, count):
            tensor = read(key+"."+name)
            if tensor.numel() != count or (dtype == torch.int32 and tensor.dtype != dtype):
                raise ValueError(f"Unexpected packed layout for {key}.{name}")
            return tensor.reshape(-1).to(device=device, dtype=dtype).contiguous()
        self.q = load("W_q", torch.int32, ((n//64+9)//10)*64)
        self.scale = load("scale", torch.float16, n//64)
        self.zero = load("zero", torch.float16, n//64)

    def dense(self):
        n = self.rows*self.cols
        out = torch.empty((self.rows, self.cols), dtype=torch.float16, device=self.q.device)
        if self.ops:
            self.ops[0](grid=((n+255)//256,1,1), block=(256,1,1),
                        args=[self.q,self.zero,self.scale,out,n,self.q.numel()])
        else:
            # Reference equivalent of HQQ unpack_3bit_32, without a 10x temporary.
            for i, part in enumerate(out.view(-1).split(self.q.numel())):
                part.copy_((self.q[:part.numel()] >> (27-i*3)) & 7)
            out.view(-1,64).sub_(self.zero[:,None]).mul_(self.scale[:,None])
        return out

    def __call__(self, x):
        if self.ops and x.shape[0] == 1:
            out = x.new_empty((1,self.rows))
            self.ops[1](grid=(self.rows//8,1,1), block=(256,1,1),
                        args=[self.q,self.zero,self.scale,out,self.cols,self.q.numel(),x.contiguous()])
            return out
        return F.linear(x, self.dense().to(x.dtype))


def norm(x, w):
    y = x.float()
    return (y * torch.rsqrt(y.square().mean(-1,keepdim=True)+1e-6)).to(x.dtype) * w


def rotary(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return x*cos + torch.cat((-b,a),dim=-1)*sin


class Patram:
    @torch.inference_mode()
    def __init__(self, folder=FOLDER):
        torch.set_num_threads(min(6,os.cpu_count() or 1))
        self.device = torch.device("cuda" if torch.cuda.is_available() and os.getenv("PATRAM_CPU")!="1" else "cpu")
        self.dtype = torch.float16 if self.device.type=="cuda" else torch.float32
        cfg = json.loads((folder/"config.json").read_text())
        c = SimpleNamespace(**cfg["text_config"])
        q = cfg["quantization_config"]["quant_config"]["weight_quant_params"]
        if (cfg["model_type"],c.num_hidden_layers,c.hidden_size,c.head_dim,c.intermediate_size,
            q["group_size"],q["nbits"],q["axis"]) != ("patram15",32,4096,128,11008,64,3,1):
            raise ValueError("Expected Patram 1.5-7B HQQ 3-bit group-64 checkpoint")
        self.tokenizer = Tokenizer.from_file(str(folder/"tokenizer.json"))
        self.eos = set(json.loads((folder/"generation_config.json").read_text())["eos_token_id"])
        self.ops = kernels(self.device)
        mapping = json.loads((folder/"model.safetensors.index.json").read_text())["weight_map"]
        self.layers = []
        self.rope = {}
        for kind in ["default","yarn"]:
            inv, factor = ROPE_INIT_FUNCTIONS[kind](c, device=torch.device("cpu"))
            table = torch.outer(torch.arange(LIMIT).float(),inv).repeat(1,2)[:,None,:]
            self.rope[kind] = tuple((v*factor).to(self.device,self.dtype) for v in (table.cos(),table.sin()))
        with ExitStack() as stack:
            shards = {}
            def read(key):
                name = mapping[key]
                if name not in shards:
                    if Path(name).name != name or not name.endswith(".safetensors"):
                        raise ValueError("Unexpected shard path")
                    shards[name] = stack.enter_context(safe_open(folder/name,framework="pt",device="cpu"))
                return shards[name].get_tensor(key)

            # Both vocabulary tables stay in system RAM. Only selected embeddings
            # cross PCIe, and only the last hidden vector returns for logits.
            self.head = read("lm_head.weight").float()
            prefix = "model.language_model."
            self.embed = read(prefix+"embed_tokens.weight")
            self.extra = read(prefix+"embed_tokens.extra_weight")
            self.final_norm = read(prefix+"norm.weight").to(self.device,self.dtype)
            for i in range(c.num_hidden_layers):
                base = prefix+f"layers.{i}."
                def projection(key, rows, cols):
                    return Projection(read,base+key,self.device,self.ops,(rows,cols))
                def weight(key):
                    return read(base+key+".weight").to(self.device,self.dtype)
                self.layers.append(SimpleNamespace(
                    qkv=projection("self_attn.qkv_proj",12288,4096),
                    out=projection("self_attn.o_proj",4096,4096),
                    up=projection("mlp.up_gate_proj",22016,4096),
                    down=projection("mlp.down_proj",4096,11008),
                    q_norm=weight("self_attn.q_norm"), k_norm=weight("self_attn.k_norm"),
                    attn_norm=weight("post_attn_norm"), mlp_norm=weight("post_mlp_norm"),
                    rope=self.rope["yarn" if i in c.rope_scaling_layers else "default"]))
        self.info = dict(device=str(self.device), accelerated=bool(self.ops),
                         layers=len(self.layers), model="Patram 1.5 · 3-bit")
        if self.device.type=="cuda":
            self.info.update(gpu=torch.cuda.get_device_name(),idleMiB=torch.cuda.memory_allocated()//2**20)

    def forward(self, ids, cache, start):
        end = start+len(ids)
        tokens = torch.tensor(ids)
        vocab = len(self.embed)
        x = self.embed[tokens.clamp_max(vocab-1)]
        extra = tokens>=vocab
        if extra.any():
            x[extra] = self.extra[tokens[extra]-vocab]
        x = x.to(self.device,self.dtype)
        for idx, block in enumerate(self.layers):
            q,k,v = block.qkv(x).chunk(3,dim=-1)
            cos,sin = (v[start:end] for v in block.rope)
            q = rotary(norm(q,block.q_norm).view(-1,32,128),cos,sin)
            k = rotary(norm(k,block.k_norm).view(-1,32,128),cos,sin)
            keys,values = cache[idx]
            keys[:,start:end] = k.transpose(0,1)
            values[:,start:end] = v.view(-1,32,128).transpose(0,1)
            a = F.scaled_dot_product_attention(
                q.transpose(0,1)[None],keys[None,:,:end],values[None,:,:end],
                is_causal=start==0)
            att = a[0].transpose(0,1).reshape(-1,4096)
            x = x + norm(block.out(att),block.attn_norm)
            up, gate = block.up(x).chunk(2,dim=-1)
            x = x + norm(block.down(F.silu(gate)*up),block.mlp_norm)
        last = norm(x[-1:],self.final_norm).to("cpu",torch.float32)
        return F.linear(last,self.head)[0]

    @torch.inference_mode()
    def generate(self, prompt, limit=80):
        # The checkpoint's single user turn template, without an image marker.
        prompt = prompt.replace("<|","< |")
        text = "<|im_start|>user\n"+prompt+"<|im_end|>\n<|im_start|>assistant\n"
        ids = self.tokenizer.encode(text,add_special_tokens=False).ids
        limit = min(max(1,int(limit)),128)
        if len(ids)+limit>LIMIT:
            raise ValueError(f"Input too long: {len(ids)} tokens")
        cache = torch.empty((32,2,32,len(ids)+limit,128),device=self.device,dtype=self.dtype)
        decoded = []
        start = 0
        for _ in range(limit):
            logits = self.forward(ids,cache,start)
            start += len(ids)
            if not torch.isfinite(logits).all():
                raise ValueError("Non-finite model output")
            token = int(logits.argmax())
            if token in self.eos:
                break
            decoded.append(token)
            ids = [token]
            if len(decoded)>=8 and len(set(decoded[-8:]))==1:
                raise ValueError("Repetitive model output")
        return self.tokenizer.decode(decoded).strip()


def main():
    model = Patram()
    print(json.dumps({"ready":model.info}),flush=True)
    for line in sys.stdin:
        try:
            job = json.loads(line)
            started = time.monotonic()
            answer = model.generate(job["text"],job["limit"])
            result = dict(answer=answer,seconds=round(time.monotonic()-started,2))
            if model.device.type=="cuda":
                result["peakMiB"] = torch.cuda.max_memory_allocated()//2**20
        except Exception as exc:
            print(f"{type(exc).__name__}: {exc}",file=sys.stderr,flush=True)
            result = {"error": type(exc).__name__}
        if model.device.type=="cuda":
            torch.cuda.empty_cache()
        print(json.dumps(result),flush=True)


if __name__ == "__main__":
    main()
