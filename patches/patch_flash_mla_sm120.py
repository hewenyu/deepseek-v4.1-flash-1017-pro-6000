#!/usr/bin/env python3
"""Surgical, idempotent SM120 prefill buffer_tag patch for SGLang's flash_mla_sm120.py.

Unlike replacing the entire file from an older upstream commit, this patcher
preserves newer SGLang symbols (such as `flashinfer_dsv4_decode_supports_num_heads`
introduced in sglang 0.5.23) while adding independent `buffer_tag="extra"` scratch
buffers for V4.1 ratio-1/2 sparse prefill 64-token page splitting.
"""
import pathlib
import shutil
import sys


def patch_file(target: pathlib.Path) -> None:
    if not target.exists():
        raise FileNotFoundError(f"Target file not found: {target}")

    orig = target.with_suffix(target.suffix + ".orig")
    if not orig.exists():
        shutil.copy2(target, orig)

    src = target.read_text(encoding="utf-8")
    if 'buffer_tag="extra"' in src and "flash_mla_sm120_split:{dev}:{buffer_tag}" in src:
        print(f"[OK] Already patched: {target}")
        return

    # Always patch cleanly from .orig if partially modified
    src = orig.read_text(encoding="utf-8")

    old1 = """    extra_idx = (
        extra_indices.squeeze(1)
        if extra_indices is not None and extra_indices.dim() == 3
        else extra_indices
    )
    output = q2.new_empty((num_tokens, num_heads, head_dim_v), dtype=torch.bfloat16)"""
    new1 = """    extra_idx = (
        extra_indices.squeeze(1)
        if extra_indices is not None and extra_indices.dim() == 3
        else extra_indices
    )
    # V4.1 ratio-1/2 sources use 256/128-token pages. The prefill
    # specialization needs 64-token pages for both sources, with independent
    # scratch buffers so converting the extra source cannot overwrite SWA.
    if extra_kv_u8 is not None and extra_kv_u8.shape[1] != _PBS_DST:
        extra_kv_u8 = _split_kv_pages_to_64(
            extra_kv_u8, extra_kv_u8.shape[1],
            touched_indices=extra_idx, buffer_tag="extra",
        )
    output = q2.new_empty((num_tokens, num_heads, head_dim_v), dtype=torch.bfloat16)"""
    if old1 not in src:
        raise RuntimeError("Hunk 1 (_flash_mla_sm120_prefill extra_idx) not matched in flash_mla_sm120.py")
    src = src.replace(old1, new1, 1)

    old2 = """def _split_kv_pages_to_64(
    kv_u8: torch.Tensor,
    src_pbs: int,
    touched_indices: Optional[torch.Tensor] = None,
) -> torch.Tensor:"""
    new2 = """def _split_kv_pages_to_64(
    kv_u8: torch.Tensor,
    src_pbs: int,
    touched_indices: Optional[torch.Tensor] = None,
    buffer_tag: str = "primary",
) -> torch.Tensor:"""
    if old2 not in src:
        raise RuntimeError("Hunk 2 (_split_kv_pages_to_64 signature) not matched in flash_mla_sm120.py")
    src = src.replace(old2, new2, 1)

    old3a = 'key = f"flash_mla_sm120_split:{dev}"'
    new3a = 'key = f"flash_mla_sm120_split:{dev}:{buffer_tag}"'
    old3b = 'mkey = f"flash_mla_sm120_mask:{dev}"'
    new3b = 'mkey = f"flash_mla_sm120_mask:{dev}:{buffer_tag}"'
    if old3a not in src or old3b not in src:
        raise RuntimeError("Hunk 3 (buffer/mask keys) not matched in flash_mla_sm120.py")
    src = src.replace(old3a, new3a, 1).replace(old3b, new3b, 1)

    target.write_text(src, encoding="utf-8")
    print(f"[PATCH] Surgically patched {target} (backup kept at {orig})")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(f"Usage: {sys.argv[0]} /path/to/sglang/kernels/ops/attention/flash_mla_sm120.py")
    patch_file(pathlib.Path(sys.argv[1]))
