# SPDX-License-Identifier: MIT
"""FlashRWKV2 — High-performance TileLang operator library for RWKV-7.

Public operators are flat-exported at the package root with module-owner prefixes
(``infer_*`` for packed inference, ``pretrain_*`` / ``rl_infctx_*`` for training,
and ``prepare_*`` / ``setup_*`` for state and metadata handles).
"""

import sys as _sys

# PyTorch must be loaded before the private native extension, which links against its libraries.
_C = None


def _extension():
    global _C
    if _C is None:
        from .compile import load_extension

        _C = load_extension().module
        _sys.modules[f"{__name__}._C"] = _C
    return _C


from .cmix import (
    cmix_grouped_nvfp4_down,
    cmix_grouped_nvfp4_layout,
    cmix_grouped_nvfp4_mm,
    cmix_routed_lora_expand,
    cmix_routed_lora_h,
    infer_cmix_deepembed_rosa_forward_varlen,
    infer_cmix_forward_varlen,
    infer_cmix_postnorm_tokenshift_forward_varlen,
    infer_cmix_rosa_forward_varlen,
    infer_cmix_routed_lora_bf16,
    infer_cmix_routed_lora_nvfp4,
    prepare_cmix_rosa_state,
    pretrain_cmix_bf16,
    pretrain_cmix_deepembed_rosa_bf16,
    pretrain_cmix_rosa_forward,
    pretrain_cmix_router_bf16,
    pretrain_cmix_shared_experts_bf16,
    pretrain_cmix_tokenshift_bf16,
)
from .embedding import infer_embedding_ln0_forward_varlen
from .head.ce import pretrain_head_ce_bf16, pretrain_head_logprob_stats
from .head.l2wrap_ce import pretrain_head_l2wrap_ce_bf16
from .head.linear import (
    infer_head_linear_all_forward_varlen,
    pretrain_head_linear_bf16,
)
from .loss.l2wrap_ce import pretrain_l2wrap_ce_bf16
from .post_norm import infer_post_norm_output_forward_varlen
from .sampling import (
    infer_sampling_forward_varlen,
    setup_sampling_states,
)
from .tmix.readout import (
    infer_tmix_readout_forward_varlen,
    infer_tmix_readout_wfp8e4m3_abf16_forward_varlen,
    infer_tmix_readout_wfp8e4m3_afp8e4m3_forward_varlen,
    pretrain_tmix_readout_bf16,
)
from .tmix.tokenshift import (
    infer_tmix_postnorm_tokenshift_forward_varlen,
    pretrain_tmix_tokenshift_bf16,
)
from .tmix.wkv7 import (
    infer_tmix_wkv7_recurrent_fp16_forward_varlen,
    infer_tmix_wkv7_recurrent_fp32io16_forward_varlen,
    prepare_tmix_wkv7_recurrent_fp16_state_from_tensor,
    prepare_tmix_wkv7_recurrent_fp32io16_state_from_tensor,
    prepare_tmix_wkv7_recurrent_metadata,
    pretrain_tmix_wkv7_recurrent_bf16,
    rl_infctx_tmix_wkv7_recurrent_bf16,
)
from .tmix.wkv_prepare import (
    infer_tmix_wkv_prepare_forward_varlen,
    infer_tmix_wkv_prepare_wfp8e4m3_abf16_forward_varlen,
    infer_tmix_wkv_prepare_wfp8e4m3_afp8e4m3_forward_varlen,
    pretrain_tmix_projection_bf16,
    pretrain_tmix_wkv_prepare_bf16,
    pretrain_tmix_wkv_prepare_from_kv_bf16,
)


def __getattr__(name):
    if name in ("tmix_wkv7_checkpoint_interval", "tmix_wkv7_suppress_boundary_save"):
        from .tmix import wkv7

        return getattr(wkv7, name)
    raise AttributeError(name)


__all__ = [
    "cmix_grouped_nvfp4_down",
    "cmix_grouped_nvfp4_layout",
    "cmix_grouped_nvfp4_mm",
    "cmix_routed_lora_expand",
    "cmix_routed_lora_h",
    "infer_cmix_deepembed_rosa_forward_varlen",
    "infer_cmix_forward_varlen",
    "infer_cmix_postnorm_tokenshift_forward_varlen",
    "infer_cmix_rosa_forward_varlen",
    "infer_cmix_routed_lora_bf16",
    "infer_cmix_routed_lora_nvfp4",
    "infer_embedding_ln0_forward_varlen",
    "infer_head_linear_all_forward_varlen",
    "infer_post_norm_output_forward_varlen",
    "infer_sampling_forward_varlen",
    "infer_tmix_postnorm_tokenshift_forward_varlen",
    "infer_tmix_readout_forward_varlen",
    "infer_tmix_readout_wfp8e4m3_abf16_forward_varlen",
    "infer_tmix_readout_wfp8e4m3_afp8e4m3_forward_varlen",
    "infer_tmix_wkv7_recurrent_fp16_forward_varlen",
    "infer_tmix_wkv7_recurrent_fp32io16_forward_varlen",
    "infer_tmix_wkv_prepare_forward_varlen",
    "infer_tmix_wkv_prepare_wfp8e4m3_abf16_forward_varlen",
    "infer_tmix_wkv_prepare_wfp8e4m3_afp8e4m3_forward_varlen",
    "prepare_cmix_rosa_state",
    "prepare_tmix_wkv7_recurrent_fp16_state_from_tensor",
    "prepare_tmix_wkv7_recurrent_fp32io16_state_from_tensor",
    "prepare_tmix_wkv7_recurrent_metadata",
    "pretrain_cmix_bf16",
    "pretrain_cmix_deepembed_rosa_bf16",
    "pretrain_cmix_rosa_forward",
    "pretrain_cmix_router_bf16",
    "pretrain_cmix_shared_experts_bf16",
    "pretrain_cmix_tokenshift_bf16",
    "pretrain_head_ce_bf16",
    "pretrain_head_l2wrap_ce_bf16",
    "pretrain_head_linear_bf16",
    "pretrain_head_logprob_stats",
    "pretrain_l2wrap_ce_bf16",
    "pretrain_tmix_projection_bf16",
    "pretrain_tmix_readout_bf16",
    "pretrain_tmix_tokenshift_bf16",
    "pretrain_tmix_wkv7_recurrent_bf16",
    "pretrain_tmix_wkv_prepare_bf16",
    "pretrain_tmix_wkv_prepare_from_kv_bf16",
    "rl_infctx_tmix_wkv7_recurrent_bf16",
    "setup_sampling_states",
    "tmix_wkv7_checkpoint_interval",
    "tmix_wkv7_suppress_boundary_save",
]

__version__ = "0.2.0a12"
