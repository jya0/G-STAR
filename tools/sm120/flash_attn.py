"""SDPA-backed stand-in for the ``flash_attn`` 2 API, for GPUs the published
flash-attn wheels do not ship kernels for (compute capability 12.0 / 12.1:
RTX 5090, 5080, 5070, 5060, RTX PRO 6000 Blackwell, DGX Spark GB10).

Why this exists
---------------
G-STAR imports ``flash_attn`` at module scope in a few places, so the package
must be importable for the model to load at all:

    gstar/vendor/model/common.py                  (FlashVarLenAttention)
    gstar/vendor/model/audio_modeling_omni.py     (audio encoder, disabled in t2i)
    gstar/vendor/model/matcha_transformer.py      (audio, disabled in t2i)
    gstar/vendor/model/sequence_parallel_utils.py (imported by modeling_omni.py)

On the text-to-image / edit path these entry points are not reached:

* Prefill runs with ``attention_mask`` and ``seqlens=None``, so
  ``LocalAttention.forward`` takes ``use_flash=False`` (plain
  ``F.scaled_dot_product_attention``).
* Decode runs the same ``use_flash=False`` branch against the KV cache.
* The DSpark image head (``MaskDepthTransformerLayer`` and
  ``_GroupedCausalTransformerLayer``) uses ``scaled_dot_product_attention``
  directly.
* ``FlashVarLenAttention`` is only built by audio code and by the legacy
  non-explicit head, neither of which a ``dspark_attn`` checkpoint constructs.

The functions below are nonetheless correct implementations, so a code path
that does call them still produces the right answer. They are mathematically
equivalent to flash-attn 2 (which also computes exact softmax), just slower:
each packed segment becomes one SDPA call. Attention here is a tiny fraction of
the runtime, because the decode loop is dominated by the LLM GEMMs and the
refiner DiT.

Install as an importable module on PYTHONPATH, ahead of any real flash-attn:

    PYTHONPATH=/path/to/G-STAR/tools/sm120:$PYTHONPATH python inference.py ...

If a real sm_120 flash-attn build is available later, drop this directory from
PYTHONPATH and it will be used instead.
"""

import torch
import torch.nn.functional as F

__version__ = "2.8.3+sdpa-sm120"

__all__ = ["flash_attn_func", "flash_attn_varlen_func", "flash_attn_varlen_kvpacked_func"]


def _segments(cu_seqlens):
    """``[0, a, a+b, ...]`` -> ``[(0, a), (a, a+b), ...]`` as Python ints."""
    if isinstance(cu_seqlens, (list, tuple)):
        bounds = [int(x) for x in cu_seqlens]
    else:
        bounds = cu_seqlens.to(torch.int64).tolist()
    return list(zip(bounds[:-1], bounds[1:]))


def _repeat_kv_varlen(x, n_rep):
    """``(total, n_kv_heads, headdim)`` -> ``(total, n_heads, headdim)``."""
    if n_rep == 1:
        return x
    total, heads, dim = x.shape
    return x[:, :, None, :].expand(total, heads, n_rep, dim).reshape(total, heads * n_rep, dim)


def _repeat_kv_dense(x, n_rep):
    """``(batch, n_kv_heads, seqlen, headdim)`` -> ``(batch, n_heads, seqlen, headdim)``."""
    if n_rep == 1:
        return x
    batch, heads, seqlen, dim = x.shape
    return x[:, :, None, :, :].expand(batch, heads, n_rep, seqlen, dim).reshape(
        batch, heads * n_rep, seqlen, dim)


def _check_window(window_size):
    if window_size is not None and tuple(window_size) != (-1, -1):
        raise NotImplementedError(
            "the sm120 SDPA flash-attn stand-in does not implement sliding-window "
            f"attention (window_size={window_size}); no G-STAR path requests it, so "
            "reaching this means a new caller needs a real flash-attn build")


def flash_attn_varlen_func(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
                          dropout_p=0.0, softmax_scale=None, causal=False,
                          window_size=(-1, -1), alibi_slopes=None, deterministic=False,
                          return_attn_probs=False, **kwargs):
    """``(total_q, nheads, headdim)`` packed sequences -> same shape.

    Mirrors the flash-attn 2 signature, including the keyword names the
    vendored callers use. ``q``/``k``/``v`` may hold different head counts
    (grouped-query attention); K/V are repeated to match.
    """
    _check_window(window_size)
    if dropout_p:
        raise NotImplementedError("inference-only stand-in does not apply attention dropout")
    if alibi_slopes is not None:
        raise NotImplementedError("the sm120 SDPA flash-attn stand-in does not implement ALiBi")

    n_rep = q.shape[1] // k.shape[1]
    outs = []
    for (qs, qe), (ks, ke) in zip(_segments(cu_seqlens_q), _segments(cu_seqlens_k)):
        # (L, H, D) -> (1, H, L, D) for SDPA
        qi = q[qs:qe].transpose(0, 1).unsqueeze(0)
        ki = _repeat_kv_varlen(k[ks:ke], n_rep).transpose(0, 1).unsqueeze(0)
        vi = _repeat_kv_varlen(v[ks:ke], n_rep).transpose(0, 1).unsqueeze(0)
        oi = F.scaled_dot_product_attention(qi, ki, vi, is_causal=causal, scale=softmax_scale)
        outs.append(oi.squeeze(0).transpose(0, 1))
    if not outs:
        return q.new_zeros(q.shape)
    return torch.cat(outs, dim=0)


def flash_attn_func(q, k, v, dropout_p=0.0, softmax_scale=None, causal=False,
                    window_size=(-1, -1), alibi_slopes=None, deterministic=False,
                    return_attn_probs=False, **kwargs):
    """Dense ``(batch, seqlen, nheads, headdim)`` -> same shape."""
    _check_window(window_size)
    if dropout_p:
        raise NotImplementedError("inference-only stand-in does not apply attention dropout")
    if alibi_slopes is not None:
        raise NotImplementedError("the sm120 SDPA flash-attn stand-in does not implement ALiBi")

    n_rep = q.shape[2] // k.shape[2]
    q, k, v = (t.transpose(1, 2) for t in (q, k, v))          # -> (B, H, S, D)
    k, v = _repeat_kv_dense(k, n_rep), _repeat_kv_dense(v, n_rep)
    out = F.scaled_dot_product_attention(q, k, v, is_causal=causal, scale=softmax_scale)
    return out.transpose(1, 2)


def flash_attn_varlen_kvpacked_func(q, kv, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
                                    dropout_p=0.0, softmax_scale=None, causal=False,
                                    window_size=(-1, -1), alibi_slopes=None,
                                    deterministic=False, return_attn_probs=False, **kwargs):
    """Varlen variant whose K and V arrive packed together as ``kv``."""
    k, v = kv.unbind(dim=1)
    return flash_attn_varlen_func(
        q, k, v,
        cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=max_seqlen_q, max_seqlen_k=max_seqlen_k,
        dropout_p=dropout_p, softmax_scale=softmax_scale, causal=causal,
        window_size=window_size, alibi_slopes=alibi_slopes,
        deterministic=deterministic, return_attn_probs=return_attn_probs, **kwargs)
