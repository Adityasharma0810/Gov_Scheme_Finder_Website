"""Patram 1.5 vision-language model.

Architecture:
    image crops -> ViT (`vision_tower`) -> attention pooling + MLP (`adapter`) -> visual tokens added onto the
    `<im_patch>` embeddings of a post-norm decoder-only language model (`language_model`).
"""

import math
from dataclasses import dataclass
from typing import Callable, Optional, Union

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from transformers.activations import ACT2FN
from transformers.cache_utils import Cache, DynamicCache
from transformers.configuration_utils import PretrainedConfig
from transformers.generation import GenerationMixin
from transformers.masking_utils import create_causal_mask, create_masks_for_generate
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS, dynamic_rope_update
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, PreTrainedModel
from transformers.models.auto import AutoModelForImageTextToText
from transformers.processing_utils import Unpack
from transformers.utils import ModelOutput, TransformersKwargs, can_return_tuple, logging

from .configuration_patram15 import (
    Patram15AdapterConfig,
    Patram15Config,
    Patram15TextConfig,
    Patram15VisionConfig,
)

logger = logging.get_logger(__name__)


# ======================================================================================================
# Outputs
# ======================================================================================================
@dataclass
class Patram15ModelOutputWithPast(BaseModelOutputWithPast):
    """
    Args:
        image_hidden_states (`torch.FloatTensor` of shape `(num_visual_tokens, hidden_size)`, *optional*):
            Visual features (after the adapter) that were added onto the `<im_patch>` embeddings.
    """

    image_hidden_states: Optional[torch.FloatTensor] = None


@dataclass
class Patram15CausalLMOutputWithPast(ModelOutput):
    """
    Args:
        loss (`torch.FloatTensor`, *optional*): Next-token prediction loss, returned when `labels` is given.
        logits (`torch.FloatTensor` of shape `(batch, seq, vocab_size)`): Language modeling scores.
        past_key_values (`Cache`, *optional*): Key/value cache for fast decoding.
        image_hidden_states (`torch.FloatTensor`, *optional*): Visual features fed to the language model.
    """

    loss: Optional[torch.FloatTensor] = None
    logits: Optional[torch.FloatTensor] = None
    past_key_values: Optional[Cache] = None
    hidden_states: Optional[tuple[torch.FloatTensor]] = None
    attentions: Optional[tuple[torch.FloatTensor]] = None
    image_hidden_states: Optional[torch.FloatTensor] = None


# ======================================================================================================
# Vision tower
# ======================================================================================================
class Patram15VisionAttention(nn.Module):
    """Bidirectional multi-head attention with biased projections.

    Used by the ViT (self-attention) and by the adapter (a pooling query attends over a window of patches).
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        input_dim: Optional[int] = None,
        attention_dropout: float = 0.0,
        float32_attention: bool = True,
    ):
        super().__init__()
        input_dim = input_dim or hidden_size
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.attention_dropout = attention_dropout
        self.float32_attention = float32_attention
        self.q_proj = nn.Linear(input_dim, num_heads * head_dim, bias=True)
        self.k_proj = nn.Linear(input_dim, num_heads * head_dim, bias=True)
        self.v_proj = nn.Linear(input_dim, num_heads * head_dim, bias=True)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden_size, bias=True)

    def forward(
        self,
        query_input: torch.Tensor,
        kv_input: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        kv_input = query_input if kv_input is None else kv_input
        batch, q_len, _ = query_input.shape
        q = self.q_proj(query_input).view(batch, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(kv_input).view(batch, -1, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv_input).view(batch, -1, self.num_heads, self.head_dim).transpose(1, 2)

        dtype = q.dtype
        if self.float32_attention:
            q, k, v = q.float(), k.float(), v.float()
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=self.attention_dropout if self.training else 0.0
        )
        out = out.transpose(1, 2).reshape(batch, q_len, -1).to(dtype)
        return self.o_proj(out)


class Patram15VisionMLP(nn.Module):
    def __init__(self, config: Patram15VisionConfig):
        super().__init__()
        self.fc1 = nn.Linear(config.hidden_size, config.intermediate_size)
        self.act = ACT2FN[config.hidden_act]
        self.fc2 = nn.Linear(config.intermediate_size, config.hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class Patram15VisionLayer(nn.Module):
    """Pre-norm transformer block."""

    def __init__(self, config: Patram15VisionConfig):
        super().__init__()
        self.self_attn = Patram15VisionAttention(
            config.hidden_size,
            config.num_attention_heads,
            config.head_dim,
            attention_dropout=config.attention_dropout,
            float32_attention=config.float32_attention,
        )
        self.mlp = Patram15VisionMLP(config)
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class Patram15VisionTower(nn.Module):
    """ViT over flattened pixel patches. Returns the output of every layer it was built with."""

    def __init__(self, config: Patram15VisionConfig, num_layers: int):
        super().__init__()
        self.config = config
        self.patch_embedding = nn.Linear(config.patch_size**2 * 3, config.hidden_size, bias=True)
        self.positional_embedding = nn.Parameter(torch.zeros(config.num_positions, config.hidden_size))
        self.layers = nn.ModuleList([Patram15VisionLayer(config) for _ in range(num_layers)])

    def _positions(self, grid: tuple[int, int]) -> torch.Tensor:
        pos = self.positional_embedding
        side = int(math.sqrt(pos.shape[0]))
        pos = pos.reshape(side, side, -1)
        if (side, side) != tuple(grid):
            pos = pos.permute(2, 0, 1)[None]
            pos = F.interpolate(pos, size=grid, mode="bicubic", align_corners=False, antialias=True)
            pos = pos[0].permute(1, 2, 0)
        return pos.reshape(-1, pos.shape[-1])

    def forward(self, patches: torch.Tensor, grid: Optional[tuple[int, int]] = None) -> list[torch.Tensor]:
        """patches: [batch, num_patches, patch_size*patch_size*3]."""
        x = self.patch_embedding(patches)
        x = x + self._positions(grid or self.config.grid_size)[None].to(x.dtype)
        hidden_states = []
        for layer in self.layers:
            x = layer(x)
            hidden_states.append(x)
        return hidden_states


# ======================================================================================================
# Adapter: vision features -> language model width
# ======================================================================================================
class Patram15Projector(nn.Module):
    """Gated MLP: down(act(gate(x)) * up(x))."""

    def __init__(self, config: Patram15AdapterConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.text_hidden_size, bias=False)
        self.act = ACT2FN[config.hidden_act]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act(self.gate_proj(x)) * self.up_proj(x))


class Patram15Adapter(nn.Module):
    """Pools each window of vision patches into one token with attention, then projects it to the LM width.

    The attention query is the mean of the valid patches in the window; padded slots are masked out.
    """

    def __init__(self, vision_config: Patram15VisionConfig, config: Patram15AdapterConfig):
        super().__init__()
        self.pool_attn = Patram15VisionAttention(
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            head_dim=config.head_dim,
            input_dim=vision_config.hidden_size * len(config.vision_feature_layers),
            attention_dropout=config.attention_dropout,
            float32_attention=config.float32_attention,
        )
        self.projector = Patram15Projector(config)

    def forward(self, features: torch.Tensor, pooling_idx: torch.Tensor) -> torch.Tensor:
        """
        features: [batch, num_crops * num_patches, dim] vision features, flattened over each example's crops.
        pooling_idx: [batch, num_tokens, window] indices into dim 1 of `features` (-1 = padding).
        Returns [num_valid_tokens, text_hidden_size].
        """
        batch, num_tokens, window = pooling_idx.shape
        valid = pooling_idx >= 0  # [batch, tokens, window]
        batch_idx = torch.arange(batch, device=pooling_idx.device)[:, None, None]
        windows = features[batch_idx, pooling_idx.clamp(min=0)]  # [batch, tokens, window, dim]
        windows = (windows * valid[..., None].to(features.dtype)).reshape(-1, window, features.shape[-1])

        mask = valid.reshape(-1, 1, 1, window)
        count = valid.reshape(-1, window).sum(-1).clamp(min=1)
        query = windows.sum(-2, keepdim=True) / count[:, None, None].to(windows.dtype)

        pooled = self.pool_attn(query, windows, attn_mask=mask).reshape(batch, num_tokens, -1)
        tokens = self.projector(pooled)
        return tokens.reshape(-1, tokens.shape[-1])[valid.any(-1).flatten()]


# ======================================================================================================
# Language model
# ======================================================================================================
class Patram15RMSNorm(nn.Module):
    def __init__(self, size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(dtype)

    def extra_repr(self) -> str:
        return f"{tuple(self.weight.shape)}, eps={self.eps}"


class Patram15Embedding(nn.Module):
    """Token embedding made of the base vocabulary plus `extra_vocab_size` extra (special-token) rows."""

    def __init__(self, vocab_size: int, extra_vocab_size: int, hidden_size: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.weight = nn.Parameter(torch.zeros(vocab_size, hidden_size))
        self.extra_weight = nn.Parameter(torch.zeros(extra_vocab_size, hidden_size))

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        # Look both tables up directly instead of materialising their concatenation on every call.
        base = F.embedding(input_ids.clamp(max=self.vocab_size - 1), self.weight)
        extra_ids = (input_ids - self.vocab_size).clamp(min=0, max=self.extra_weight.shape[0] - 1)
        extra = F.embedding(extra_ids, self.extra_weight)
        return torch.where((input_ids < self.vocab_size)[..., None], base, extra)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim: int = 1):
    cos, sin = cos.unsqueeze(unsqueeze_dim), sin.unsqueeze(unsqueeze_dim)
    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)


class Patram15RotaryEmbedding(nn.Module):
    inv_freq: torch.Tensor

    def __init__(self, config: Patram15TextConfig, rope_type: Optional[str] = None, device=None):
        super().__init__()
        if rope_type is None:
            scaling = config.rope_scaling if isinstance(config.rope_scaling, dict) else {}
            rope_type = scaling.get("rope_type", scaling.get("type", "default"))
        self.rope_type = rope_type
        self.config = config
        self.max_seq_len_cached = self.original_max_seq_len = config.max_position_embeddings
        inv_freq, self.attention_scaling = ROPE_INIT_FUNCTIONS[rope_type](config, device)
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.original_inv_freq = self.inv_freq

    @torch.no_grad()
    @dynamic_rope_update
    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        inv_freq = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1).to(x.device)
        positions = position_ids[:, None, :].float()
        device_type = x.device.type if x.device.type != "mps" else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):  # keep float32
            freqs = (inv_freq @ positions).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos, sin = emb.cos() * self.attention_scaling, emb.sin() * self.attention_scaling
        return cos.to(x.dtype), sin.to(x.dtype)


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """[batch, kv_heads, seq, dim] -> [batch, kv_heads * n_rep, seq, dim]."""
    if n_rep == 1:
        return hidden_states
    batch, kv_heads, seq, dim = hidden_states.shape
    return hidden_states[:, :, None].expand(batch, kv_heads, n_rep, seq, dim).reshape(batch, kv_heads * n_rep, seq, dim)


def eager_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    scaling: float,
    dropout: float = 0.0,
    **kwargs,
):
    key = repeat_kv(key, module.num_key_value_groups)
    value = repeat_kv(value, module.num_key_value_groups)
    weights = torch.matmul(query, key.transpose(2, 3)) * scaling
    if attention_mask is not None:
        weights = weights + attention_mask[:, :, :, : key.shape[-2]]
    weights = F.softmax(weights, dim=-1, dtype=torch.float32).to(query.dtype)
    weights = F.dropout(weights, p=dropout, training=module.training)
    return torch.matmul(weights, value).transpose(1, 2).contiguous(), weights


class Patram15Attention(nn.Module):
    """Causal self-attention with a fused QKV projection and RMS-normalised queries/keys."""

    def __init__(self, config: Patram15TextConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.is_causal = True

        q_size = config.num_attention_heads * config.head_dim
        kv_size = config.num_key_value_heads * config.head_dim
        self.split_sizes = (q_size, kv_size, kv_size)
        self.qkv_proj = nn.Linear(config.hidden_size, sum(self.split_sizes), bias=config.qkv_bias)
        self.o_proj = nn.Linear(q_size, config.hidden_size, bias=False)

        self.q_norm = self.k_norm = None
        self.qk_norm_per_head = config.qk_norm_per_head
        if config.use_qk_norm:
            # Normalise either over the whole projection or independently inside every head.
            self.q_norm = Patram15RMSNorm(self.head_dim if self.qk_norm_per_head else q_size, config.rms_norm_eps)
            self.k_norm = Patram15RMSNorm(self.head_dim if self.qk_norm_per_head else kv_size, config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        past_key_values: Optional[Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        input_shape = hidden_states.shape[:-1]
        head_shape = (*input_shape, -1, self.head_dim)

        q, k, v = self.qkv_proj(hidden_states).split(self.split_sizes, dim=-1)
        if self.q_norm is not None and not self.qk_norm_per_head:
            q, k = self.q_norm(q), self.k_norm(k)
        q, k, v = q.view(head_shape), k.view(head_shape), v.view(head_shape)
        if self.q_norm is not None and self.qk_norm_per_head:
            q, k = self.q_norm(q), self.k_norm(k)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        if past_key_values is not None:
            k, v = past_key_values.update(
                k, v, self.layer_idx, {"sin": sin, "cos": cos, "cache_position": cache_position}
            )

        attention_fn: Callable = eager_attention_forward
        if self.config._attn_implementation != "eager":
            attention_fn = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]
        out, weights = attention_fn(
            self,
            q,
            k,
            v,
            attention_mask,
            dropout=self.config.attention_dropout if self.training else 0.0,
            scaling=self.scaling,
            **kwargs,
        )
        return self.o_proj(out.reshape(*input_shape, -1).contiguous()), weights


class Patram15MLP(nn.Module):
    """SwiGLU feed-forward. `up_gate_proj` stores the up half first, then the gate half."""

    def __init__(self, config: Patram15TextConfig):
        super().__init__()
        self.up_gate_proj = nn.Linear(config.hidden_size, config.intermediate_size * 2, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        self.act = ACT2FN[config.hidden_act]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        up, gate = self.up_gate_proj(x).chunk(2, dim=-1)
        return self.down_proj(self.act(gate) * up)


class Patram15DecoderLayer(GradientCheckpointingLayer):
    """Post-norm block: the norm is applied to each sub-layer's output, before the residual add."""

    def __init__(self, config: Patram15TextConfig, layer_idx: int):
        super().__init__()
        self.self_attn = Patram15Attention(config, layer_idx)
        self.mlp = Patram15MLP(config)
        self.post_attn_norm = Patram15RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_mlp_norm = Patram15RMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        attn_out, attn_weights = self.self_attn(
            hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            cache_position=cache_position,
            **kwargs,
        )
        hidden_states = hidden_states + self.post_attn_norm(attn_out)
        hidden_states = hidden_states + self.post_mlp_norm(self.mlp(hidden_states))
        return hidden_states, attn_weights


class Patram15PreTrainedModel(PreTrainedModel):
    config: Patram15Config
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["Patram15DecoderLayer", "Patram15VisionLayer"]
    _skip_keys_device_placement = "past_key_values"
    _supports_flash_attn = True
    _supports_sdpa = True
    _can_compile_fullgraph = True
    _supports_attention_backend = True

    def _init_weights(self, module):
        std = self.config.initializer_range
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, Patram15Embedding):
            module.weight.data.normal_(mean=0.0, std=std)
            module.extra_weight.data.normal_(mean=0.0, std=std)
        elif isinstance(module, Patram15RMSNorm):
            module.weight.data.fill_(1.0)
        elif isinstance(module, nn.LayerNorm):
            module.weight.data.fill_(1.0)
            module.bias.data.zero_()


class Patram15TextModel(Patram15PreTrainedModel):
    config: Patram15TextConfig
    _no_split_modules = ["Patram15DecoderLayer"]

    def __init__(self, config: Patram15TextConfig):
        super().__init__(config)
        self.embed_tokens = Patram15Embedding(config.vocab_size, config.extra_vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [Patram15DecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = Patram15RMSNorm(config.hidden_size, config.rms_norm_eps)

        # Some layers use YaRN-scaled RoPE, the others plain RoPE.
        if config.rope_scaling is None:
            scaled_layers = set()
        elif config.rope_scaling_layers is None:
            scaled_layers = set(range(config.num_hidden_layers))
        else:
            scaled_layers = set(config.rope_scaling_layers)
        self.layer_rope = ["scaled" if i in scaled_layers else "default" for i in range(config.num_hidden_layers)]
        self.rotary_embs = nn.ModuleDict()
        if "default" in self.layer_rope:
            self.rotary_embs["default"] = Patram15RotaryEmbedding(config, rope_type="default")
        if "scaled" in self.layer_rope:
            self.rotary_embs["scaled"] = Patram15RotaryEmbedding(config)

        self.gradient_checkpointing = False
        self.post_init()

    def get_input_embeddings(self) -> nn.Module:
        return self.embed_tokens

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.embed_tokens = value

    @can_return_tuple
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[Union[torch.Tensor, dict]] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutputWithPast:
        output_attentions = self.config.output_attentions if output_attentions is None else output_attentions
        output_hidden_states = self.config.output_hidden_states if output_hidden_states is None else output_hidden_states
        use_cache = self.config.use_cache if use_cache is None else use_cache

        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if self.gradient_checkpointing and self.training and use_cache:
            logger.warning_once("`use_cache=True` is incompatible with gradient checkpointing. Setting `use_cache=False`.")
            use_cache = False

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids * (input_ids != -1).to(input_ids.dtype))

        if use_cache and past_key_values is None and not torch.jit.is_tracing():
            past_key_values = DynamicCache(config=self.config)
        if cache_position is None:
            seen = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position = torch.arange(seen, seen + inputs_embeds.shape[1], device=inputs_embeds.device)
        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)

        causal_mask = attention_mask
        if not isinstance(causal_mask, dict):  # `generate` may already have built it
            causal_mask = create_causal_mask(
                config=self.config,
                input_embeds=inputs_embeds,
                attention_mask=attention_mask,
                cache_position=cache_position,
                past_key_values=past_key_values,
                position_ids=position_ids,
            )

        hidden_states = inputs_embeds
        rope = {name: emb(hidden_states, position_ids) for name, emb in self.rotary_embs.items()}

        all_hidden_states = () if output_hidden_states else None
        all_attentions = () if output_attentions else None
        for layer, rope_name in zip(self.layers, self.layer_rope):
            if output_hidden_states:
                all_hidden_states += (hidden_states,)
            hidden_states, weights = layer(
                hidden_states,
                position_embeddings=rope[rope_name],
                attention_mask=causal_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                cache_position=cache_position,
                **kwargs,
            )
            if output_attentions:
                all_attentions += (weights,)

        hidden_states = self.norm(hidden_states)
        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values,
            hidden_states=all_hidden_states,
            attentions=all_attentions,
        )


# ======================================================================================================
# Full model
# ======================================================================================================
def visual_token_mask_function(token_type_ids: Optional[torch.Tensor]) -> Optional[Callable]:
    """Mask function that lets visual tokens attend to each other bidirectionally (OR-ed with the causal mask)."""
    if token_type_ids is None:
        return None

    def inner_mask(batch_idx: int, head_idx: int, q_idx: int, kv_idx: int) -> bool:
        # The static-cache length can exceed the prompt length: out-of-range kv positions are never visual.
        in_range = kv_idx < token_type_ids.shape[1]
        kv_type = torch.where(in_range, token_type_ids[batch_idx, torch.where(in_range, kv_idx, 0)], 0)
        return (token_type_ids[batch_idx, q_idx] == 1) & (kv_type == 1)

    return inner_mask


def group_visual_inputs(
    pixels: torch.Tensor,
    token_pooling: torch.Tensor,
    items_per_example: torch.Tensor,
    views_per_item: torch.Tensor,
    tokens_per_item: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Regroup the processor's flat per-item outputs into per-example padded batches.

    Args:
        pixels: [total_views, num_patches, patch_pixels] patches of every image crop / video frame in the batch.
        token_pooling: [total_tokens, window] patch indices to pool, relative to each item's own patches.
        items_per_example: [batch] how many images (or videos) every example contains.
        views_per_item / tokens_per_item: [num_items] views (crops/frames) and visual tokens of every item.

    Returns:
        pixels [batch, max_views, num_patches, patch_pixels] and token_pooling [batch, max_tokens, window], both
        padded with -1, where pooling indices now address the flattened views of their own example.
    """
    num_patches = pixels.shape[1]
    views, tokens = views_per_item.tolist(), tokens_per_item.tolist()
    if sum(views) != pixels.shape[0] or sum(tokens) != token_pooling.shape[0]:
        raise ValueError(
            f"Visual inputs do not match their grids: expected {sum(views)} views / {sum(tokens)} tokens, "
            f"got {pixels.shape[0]} / {token_pooling.shape[0]}."
        )

    example_pixels, example_pooling = [], []
    item = view_start = token_start = 0
    for count in items_per_example.tolist():
        item_ids = range(item, item + count)
        n_views = sum(views[i] for i in item_ids)
        n_tokens = sum(tokens[i] for i in item_ids)
        pooling = token_pooling[token_start : token_start + n_tokens].clone()

        row, patch_offset = 0, 0
        for i in item_ids:  # shift each item's indices past the patches of the items before it
            block = pooling[row : row + tokens[i]]
            pooling[row : row + tokens[i]] = torch.where(block >= 0, block + patch_offset, block)
            row += tokens[i]
            patch_offset += views[i] * num_patches

        example_pixels.append(pixels[view_start : view_start + n_views])
        example_pooling.append(pooling)
        item += count
        view_start += n_views
        token_start += n_tokens

    return (
        pad_sequence(example_pixels, batch_first=True, padding_value=-1),
        pad_sequence(example_pooling, batch_first=True, padding_value=-1),
    )


class Patram15Model(Patram15PreTrainedModel):
    _checkpoint_conversion_mapping = {}
    accepts_loss_kwargs = False
    config: Patram15Config

    def __init__(self, config: Patram15Config):
        super().__init__(config)
        self.language_model = Patram15TextModel(config.text_config)

        # Only the ViT layers that the adapter reads are built.
        num_vit_layers = config.vision_config.num_hidden_layers
        self.vision_layer_ids = [
            layer % num_vit_layers for layer in config.adapter_config.vision_feature_layers
        ]
        self.vision_tower = Patram15VisionTower(config.vision_config, num_layers=max(self.vision_layer_ids) + 1)
        self.adapter = Patram15Adapter(config.vision_config, config.adapter_config)
        self.post_init()

    def get_input_embeddings(self) -> nn.Module:
        return self.language_model.embed_tokens

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.language_model.embed_tokens = value

    def set_decoder(self, decoder) -> None:
        self.language_model = decoder

    def get_decoder(self) -> nn.Module:
        return self.language_model

    @property
    def device(self) -> torch.device:
        return self.language_model.norm.weight.device

    # ------------------------------------------------------------------ visual inputs
    def _group_images(self, input_ids, pixel_values, image_token_pooling, image_grids, image_num_crops):
        # Every image contributes two `<im_end>` tokens (global view and high-res view).
        per_example = (input_ids == self.config.image_end_token_id).sum(1) // 2
        if image_grids.shape[0] != int(per_example.sum()):
            raise ValueError(f"Expected {int(per_example.sum())} image grids, got {image_grids.shape[0]}.")
        tokens_per_image = image_grids[:, :2].prod(1) + image_grids[:, 2:].prod(1)
        return group_visual_inputs(pixel_values, image_token_pooling, per_example, image_num_crops, tokens_per_image)

    def _group_videos(self, input_ids, pixel_values_videos, video_token_pooling, video_grids):
        end_id = self.config.frame_end_token_id if self.config.use_frame_special_tokens else self.config.image_end_token_id
        per_example = (input_ids == end_id).any(dim=1).long()  # at most one video per example
        if video_grids.shape[0] != int(per_example.sum()):
            raise ValueError(f"Expected {int(per_example.sum())} videos, got {video_grids.shape[0]}.")
        return group_visual_inputs(
            pixel_values_videos, video_token_pooling, per_example, video_grids[:, 0], video_grids.prod(1)
        )

    def get_visual_features(self, patches: torch.Tensor, token_pooling: torch.Tensor) -> torch.Tensor:
        """patches: [batch, views, num_patches, patch_pixels]; token_pooling: [batch, tokens, window]."""
        batch, views, num_patches, _ = patches.shape
        tower_dtype = self.vision_tower.patch_embedding.weight.dtype
        patches = patches.to(device=self.vision_tower.patch_embedding.weight.device, dtype=tower_dtype)
        hidden = self.vision_tower(patches.view(batch * views, num_patches, -1))
        features = torch.cat([hidden[i] for i in self.vision_layer_ids], dim=-1)
        features = features.view(batch, views * num_patches, -1)
        return self.adapter(features, token_pooling)

    def build_inputs_embeds(
        self,
        input_ids: torch.LongTensor,
        patches: Optional[torch.Tensor] = None,
        token_pooling: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        embeds = self.language_model.embed_tokens(input_ids * (input_ids != -1).to(input_ids.dtype))
        if patches is None:
            return embeds, None
        features = self.get_visual_features(patches, token_pooling).to(embeds.device, embeds.dtype)
        is_slot = input_ids == self.config.image_patch_token_id
        if int(is_slot.sum()) != len(features):
            raise ValueError(f"Found {int(is_slot.sum())} <im_patch> slots but {len(features)} visual features.")
        embeds = embeds.clone()
        embeds[is_slot] = embeds[is_slot] + features
        return embeds, features

    # ------------------------------------------------------------------ forward
    @can_return_tuple
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        pixel_values: Optional[torch.FloatTensor] = None,
        image_token_pooling: Optional[torch.Tensor] = None,
        image_grids: Optional[torch.Tensor] = None,
        image_num_crops: Optional[torch.Tensor] = None,
        pixel_values_videos: Optional[torch.Tensor] = None,
        video_token_pooling: Optional[torch.Tensor] = None,
        video_grids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        past_key_values: Optional[Cache] = None,
        token_type_ids: Optional[torch.LongTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> Union[tuple, Patram15ModelOutputWithPast]:
        output_attentions = self.config.output_attentions if output_attentions is None else output_attentions
        output_hidden_states = self.config.output_hidden_states if output_hidden_states is None else output_hidden_states
        use_cache = self.config.use_cache if use_cache is None else use_cache

        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if pixel_values is not None and pixel_values_videos is not None:
            raise ValueError("pixel_values and pixel_values_videos cannot be provided at the same time")

        patches = token_pooling = None
        if input_ids is None and (pixel_values is not None or pixel_values_videos is not None):
            raise ValueError("Visual inputs require `input_ids` to locate the visual token slots.")
        if pixel_values is not None:
            patches, token_pooling = self._group_images(
                input_ids, pixel_values, image_token_pooling, image_grids, image_num_crops
            )
        elif pixel_values_videos is not None:
            patches, token_pooling = self._group_videos(
                input_ids, pixel_values_videos, video_token_pooling, video_grids
            )
        if patches is not None and inputs_embeds is not None:
            raise ValueError("You cannot specify both visual inputs and inputs_embeds at the same time.")

        image_features = None
        if inputs_embeds is None:
            inputs_embeds, image_features = self.build_inputs_embeds(input_ids, patches, token_pooling)

        if cache_position is None:
            seen = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position = torch.arange(seen, seen + inputs_embeds.shape[1], device=inputs_embeds.device)

        causal_mask = attention_mask
        if not isinstance(causal_mask, dict):  # `generate` may already have built it
            mask_kwargs = {
                "config": self.config.get_text_config(),
                "input_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "cache_position": cache_position,
                "past_key_values": past_key_values,
                "position_ids": position_ids,
            }
            # Visual tokens attend bidirectionally, but only while the prompt is being prefilled.
            is_prefill = (
                not use_cache
                or past_key_values is None
                or not past_key_values.is_initialized
                or patches is not None
            )
            if token_type_ids is not None and is_prefill:
                mask_kwargs["or_mask_function"] = visual_token_mask_function(token_type_ids.to(cache_position.device))
            causal_mask = create_causal_mask(**mask_kwargs)

        outputs = self.language_model(
            attention_mask=causal_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            cache_position=cache_position,
            **kwargs,
        )
        return Patram15ModelOutputWithPast(
            last_hidden_state=outputs.last_hidden_state,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_hidden_states=image_features,
        )


class Patram15ForConditionalGeneration(Patram15PreTrainedModel, GenerationMixin):
    _checkpoint_conversion_mapping = {}
    _tied_weights_keys = []  # input embeddings and lm_head are not tied
    accepts_loss_kwargs = False
    config: Patram15Config

    def __init__(self, config: Patram15Config):
        super().__init__(config)
        self.model = Patram15Model(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab_size, bias=False)
        self.vocab_size = config.text_config.vocab_size
        self.post_init()

    def get_input_embeddings(self) -> nn.Module:
        return self.model.get_input_embeddings()

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.model.set_input_embeddings(value)

    def set_decoder(self, decoder) -> None:
        self.model.set_decoder(decoder)

    def get_decoder(self) -> nn.Module:
        return self.model.get_decoder()

    @property
    def language_model(self) -> nn.Module:
        return self.model.language_model

    @property
    def vision_tower(self) -> nn.Module:
        return self.model.vision_tower

    @property
    def adapter(self) -> nn.Module:
        return self.model.adapter

    @can_return_tuple
    def forward(
        self,
        input_ids: torch.LongTensor = None,
        pixel_values: Optional[torch.Tensor] = None,
        image_token_pooling: Optional[torch.Tensor] = None,
        image_grids: Optional[torch.Tensor] = None,
        image_num_crops: Optional[torch.Tensor] = None,
        pixel_values_videos: Optional[torch.Tensor] = None,
        video_token_pooling: Optional[torch.Tensor] = None,
        video_grids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        token_type_ids: Optional[torch.LongTensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        logits_to_keep: Union[int, torch.Tensor] = 0,
        **kwargs: Unpack[TransformersKwargs],
    ) -> Union[tuple, Patram15CausalLMOutputWithPast]:
        r"""
        ```python
        >>> from PIL import Image
        >>> from transformers import AutoModelForImageTextToText, AutoProcessor

        >>> model = AutoModelForImageTextToText.from_pretrained("<path>", trust_remote_code=True)
        >>> processor = AutoProcessor.from_pretrained("<path>", trust_remote_code=True)

        >>> messages = [{"role": "user", "content": [
        ...     {"type": "text", "text": "What's in the image?"}, {"type": "image", "image": Image.open("x.jpg")}]}]
        >>> inputs = processor.apply_chat_template(
        ...     messages, tokenize=True, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        >>> generated = model.generate(**inputs, max_new_tokens=64)
        >>> processor.post_process_image_text_to_text(generated[:, inputs["input_ids"].size(1):])[0]
        ```"""
        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_token_pooling=image_token_pooling,
            image_grids=image_grids,
            image_num_crops=image_num_crops,
            pixel_values_videos=pixel_values_videos,
            video_token_pooling=video_token_pooling,
            video_grids=video_grids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            token_type_ids=token_type_ids,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            cache_position=cache_position,
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state
        keep = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, keep, :])

        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.vocab_size)

        return Patram15CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_hidden_states=outputs.image_hidden_states,
        )

    def prepare_inputs_for_generation(
        self,
        input_ids: torch.LongTensor,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        pixel_values: Optional[torch.FloatTensor] = None,
        image_token_pooling: Optional[torch.Tensor] = None,
        image_grids: Optional[torch.Tensor] = None,
        image_num_crops: Optional[torch.Tensor] = None,
        pixel_values_videos: Optional[torch.Tensor] = None,
        video_token_pooling: Optional[torch.Tensor] = None,
        video_grids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.LongTensor] = None,
        cache_position: Optional[torch.LongTensor] = None,
        logits_to_keep: Optional[Union[int, torch.Tensor]] = None,
        **kwargs,
    ):
        model_inputs = super().prepare_inputs_for_generation(
            input_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            cache_position=cache_position,
            logits_to_keep=logits_to_keep,
            token_type_ids=token_type_ids,
            **kwargs,
        )
        # Visual inputs are only needed for the prefill step.
        if cache_position[0] == 0:
            model_inputs.update(
                pixel_values=pixel_values,
                image_token_pooling=image_token_pooling,
                image_grids=image_grids,
                image_num_crops=image_num_crops,
                pixel_values_videos=pixel_values_videos,
                video_token_pooling=video_token_pooling,
                video_grids=video_grids,
            )
        return model_inputs

    @staticmethod
    def create_masks_for_generate(
        config: PretrainedConfig,
        input_embeds: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        cache_position: torch.Tensor,
        past_key_values: Optional[Cache],
        position_ids: Optional[torch.Tensor],
        token_type_ids: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> dict:
        mask_kwargs = {
            "config": config.get_text_config(),
            "input_embeds": input_embeds,
            "attention_mask": attention_mask,
            "cache_position": cache_position,
            "past_key_values": past_key_values,
            "position_ids": position_ids,
        }
        if token_type_ids is not None and input_embeds.shape[1] != 1:  # prefill only
            mask_kwargs["or_mask_function"] = visual_token_mask_function(token_type_ids.to(cache_position.device))
        return create_masks_for_generate(**mask_kwargs)


AutoModelForImageTextToText.register(Patram15Config, Patram15ForConditionalGeneration)
