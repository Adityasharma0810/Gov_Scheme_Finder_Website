"""Configuration classes for Patram 1.5."""

from typing import Any, Optional

from transformers import PretrainedConfig
from transformers.modeling_rope_utils import rope_config_validation


class Patram15VisionConfig(PretrainedConfig):
    """Configuration of the Patram 1.5 vision tower (a plain ViT over 14x14 pixel patches)."""

    model_type = "patram15_vision"
    base_config_key = "vision_config"

    def __init__(
        self,
        hidden_size: int = 1152,
        intermediate_size: int = 4304,
        num_hidden_layers: int = 27,
        num_attention_heads: int = 16,
        head_dim: int = 72,
        hidden_act: str = "gelu_pytorch_tanh",
        layer_norm_eps: float = 1e-6,
        image_size: tuple[int, int] = (378, 378),
        patch_size: int = 14,
        attention_dropout: float = 0.0,
        float32_attention: bool = True,
        initializer_range: float = 0.02,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.head_dim = head_dim
        self.hidden_act = hidden_act
        self.layer_norm_eps = layer_norm_eps
        self.image_size = tuple(image_size)
        self.patch_size = patch_size
        self.attention_dropout = attention_dropout
        self.float32_attention = float32_attention
        self.initializer_range = initializer_range

    @property
    def grid_size(self) -> tuple[int, int]:
        """Number of patches along (height, width) for the native input resolution."""
        return self.image_size[0] // self.patch_size, self.image_size[1] // self.patch_size

    @property
    def num_positions(self) -> int:
        grid_h, grid_w = self.grid_size
        return grid_h * grid_w


class Patram15AdapterConfig(PretrainedConfig):
    """Configuration of the adapter that pools vision features and projects them to the LM width."""

    model_type = "patram15_adapter"
    base_config_key = "adapter_config"

    def __init__(
        self,
        vision_feature_layers: tuple[int, ...] = (-3, -9),
        hidden_size: int = 1152,
        intermediate_size: int = 11008,
        num_attention_heads: int = 16,
        head_dim: int = 72,
        text_hidden_size: int = 4096,
        hidden_act: str = "silu",
        attention_dropout: float = 0.0,
        float32_attention: bool = True,
        initializer_range: float = 0.02,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.vision_feature_layers = tuple(vision_feature_layers)
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_attention_heads = num_attention_heads
        self.head_dim = head_dim
        self.text_hidden_size = text_hidden_size
        self.hidden_act = hidden_act
        self.attention_dropout = attention_dropout
        self.float32_attention = float32_attention
        self.initializer_range = initializer_range


class Patram15TextConfig(PretrainedConfig):
    """Configuration of the Patram 1.5 language model (post-norm decoder with fused QKV and YaRN RoPE)."""

    model_type = "patram15_text"
    base_config_key = "text_config"
    keys_to_ignore_at_inference = ["past_key_values"]
    base_model_tp_plan = {
        "layers.*.self_attn.qkv_proj": "colwise",
        "layers.*.self_attn.o_proj": "rowwise",
        "layers.*.mlp.up_gate_proj": "colwise",
        "layers.*.mlp.down_proj": "rowwise",
    }
    base_model_pp_plan = {
        "embed_tokens": (["input_ids"], ["inputs_embeds"]),
        "layers": (["hidden_states", "attention_mask"], ["hidden_states"]),
        "norm": (["hidden_states"], ["hidden_states"]),
    }

    def __init__(
        self,
        hidden_size: int = 4096,
        intermediate_size: int = 11008,
        num_hidden_layers: int = 32,
        num_attention_heads: int = 32,
        num_key_value_heads: Optional[int] = None,
        head_dim: int = 128,
        vocab_size: int = 100278,
        extra_vocab_size: int = 128,
        qkv_bias: bool = False,
        hidden_act: str = "silu",
        rms_norm_eps: float = 1e-6,
        use_qk_norm: bool = True,
        qk_norm_per_head: bool = False,
        max_position_embeddings: int = 65536,
        rope_theta: float = 500000.0,
        rope_scaling: Optional[dict[str, Any]] = None,
        rope_scaling_layers: Optional[list[int]] = None,
        attention_dropout: float = 0.0,
        initializer_range: float = 0.02,
        use_cache: bool = True,
        tie_word_embeddings: bool = False,
        **kwargs,
    ):
        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads or num_attention_heads
        self.head_dim = head_dim
        self.vocab_size = vocab_size
        self.extra_vocab_size = extra_vocab_size
        self.qkv_bias = qkv_bias
        self.hidden_act = hidden_act
        self.rms_norm_eps = rms_norm_eps
        self.use_qk_norm = use_qk_norm
        self.qk_norm_per_head = qk_norm_per_head
        self.max_position_embeddings = max_position_embeddings
        self.rope_theta = rope_theta
        self.rope_scaling = rope_scaling
        self.rope_scaling_layers = rope_scaling_layers
        self.attention_dropout = attention_dropout
        self.initializer_range = initializer_range
        self.use_cache = use_cache
        rope_config_validation(self)


class Patram15Config(PretrainedConfig):
    """Top-level configuration of [`Patram15ForConditionalGeneration`]."""

    model_type = "patram15"
    sub_configs = {
        "text_config": Patram15TextConfig,
        "vision_config": Patram15VisionConfig,
        "adapter_config": Patram15AdapterConfig,
    }

    def __init__(
        self,
        text_config: Optional[dict | Patram15TextConfig] = None,
        vision_config: Optional[dict | Patram15VisionConfig] = None,
        adapter_config: Optional[dict | Patram15AdapterConfig] = None,
        image_start_token_id: Optional[int] = None,
        low_res_image_start_token_id: Optional[int] = None,
        image_end_token_id: Optional[int] = None,
        image_patch_token_id: Optional[int] = None,
        image_low_res_token_id: Optional[int] = None,
        image_col_token_id: Optional[int] = None,
        frame_start_token_id: Optional[int] = None,
        frame_end_token_id: Optional[int] = None,
        use_frame_special_tokens: bool = True,
        initializer_range: float = 0.02,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.text_config = self._build(text_config, Patram15TextConfig)
        self.vision_config = self._build(vision_config, Patram15VisionConfig)
        self.adapter_config = self._build(adapter_config, Patram15AdapterConfig)
        self.image_start_token_id = image_start_token_id
        self.low_res_image_start_token_id = low_res_image_start_token_id
        self.image_end_token_id = image_end_token_id
        self.image_patch_token_id = image_patch_token_id
        self.image_low_res_token_id = image_low_res_token_id
        self.image_col_token_id = image_col_token_id
        self.frame_start_token_id = frame_start_token_id
        self.frame_end_token_id = frame_end_token_id
        self.use_frame_special_tokens = use_frame_special_tokens
        self.initializer_range = initializer_range

    @staticmethod
    def _build(value, config_cls):
        if value is None:
            return config_cls()
        if isinstance(value, dict):
            return config_cls(**value)
        return value

    # Convenience accessors so generic HF utilities (cache, masks, generate) can read LM attributes.
    @property
    def num_attention_heads(self) -> int:
        return self.text_config.num_attention_heads

    @property
    def num_key_value_heads(self) -> int:
        return self.text_config.num_key_value_heads

    @property
    def head_dim(self) -> int:
        return self.text_config.head_dim

    @property
    def num_hidden_layers(self) -> int:
        return self.text_config.num_hidden_layers

    @property
    def hidden_size(self) -> int:
        return self.text_config.hidden_size

    @property
    def vocab_size(self) -> int:
        return self.text_config.vocab_size

    @property
    def max_position_embeddings(self) -> int:
        return self.text_config.max_position_embeddings


for _cls in (Patram15VisionConfig, Patram15AdapterConfig, Patram15TextConfig, Patram15Config):
    _cls.register_for_auto_class()
