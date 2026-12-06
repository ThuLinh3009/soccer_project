"""(copy of yes_flow/sn_compat.py, in paper/sn_common since v8.25) Compatibility fix so that SoccerNarrate's published inference code imports with transformers 4.57.1 (v8.10).

Their streaming_vlm/inference/inference.py always imports two model paths:
- qwen2_5/* (Qwen2.5-VL = SoccerNarrate-7B, the one that runs) needs transformers >= 4.56: ALL_ATTENTION_FUNCTIONS,
  eager_attention_forward (modeling_qwen2_5_vl), DynamicLayer (cache_utils);
- qwen2/* (the older Qwen2-VL base, never run for SoccerNarrate-7B) imports two names that transformers removed after
  4.52: flash_attn_varlen_func from modeling_qwen2_vl and _flash_attention_forward from modeling_qwen2_5_vl.
No single release has both; their requirement files (4.51.3 / 4.52.4) do not match their code, and the checkpoint's
config.json was written by transformers 4.57.1. So we use 4.57.1 and put the two old names back before their code
is imported. Checked in a Linux Python 3.11 container: with these two names, inference.py imports; nothing else is
missing. The Qwen2.5 path is not changed.
"""


def patch():
    import transformers.modeling_flash_attention_utils as fa_utils
    import transformers.models.qwen2_5_vl.modeling_qwen2_5_vl as q25
    import transformers.models.qwen2_vl.modeling_qwen2_vl as q2
    if not hasattr(q2, "flash_attn_varlen_func"):
        try:
            from flash_attn import flash_attn_varlen_func
        except ImportError:  # no flash-attn (CPU test): only the unused Qwen2-VL path would call it
            def flash_attn_varlen_func(*args, **kwargs):
                raise RuntimeError("flash-attn is not installed")
        q2.flash_attn_varlen_func = flash_attn_varlen_func
    if not hasattr(q25, "_flash_attention_forward"):
        q25._flash_attention_forward = fa_utils._flash_attention_forward
    # Their qwen2_5/language_forward.py reads self._flash_attn_uses_top_left_mask, set by the attention class of
    # transformers <= 4.52 (False for flash-attn >= 2.1); newer releases no longer have it.
    if not hasattr(q25.Qwen2_5_VLAttention, "_flash_attn_uses_top_left_mask"):
        check = getattr(fa_utils, "flash_attn_supports_top_left_mask", None)
        q25.Qwen2_5_VLAttention._flash_attn_uses_top_left_mask = bool(check()) if check else False
    # Their qwen2_5/model_forward.py uses get_video_features(...) / get_image_features(...) as one tensor
    # (video_embeds.shape[0]); transformers >= 4.53 returns the same rows split per video (a tuple). Join them back:
    # same numbers, same order. Only their forward calls these (convert_qwen2_5_to_streaming replaces model.forward).
    import torch
    for name in ("get_video_features", "get_image_features"):
        fn = getattr(q25.Qwen2_5_VLModel, name, None)
        if fn is None or getattr(fn, "_sn_joined", False):
            continue

        def joined(self, *args, _fn=fn, **kwargs):
            out = _fn(self, *args, **kwargs)
            return torch.cat(list(out), dim=0) if isinstance(out, (tuple, list)) else out
        joined._sn_joined = True
        setattr(q25.Qwen2_5_VLModel, name, joined)
