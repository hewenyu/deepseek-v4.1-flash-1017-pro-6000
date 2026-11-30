"""Decoupled SM120 PagedIndexerMetadata patch + optional sybil Engram hook.

- DSV41_SM120_PATCH=1 (default): forces DeepGEMM split-128 metadata planning on
  SM120 for DeepSeek-V4.1 ratio-1/2 indexers, independent of Engram offload mode.
- DSV41_USE_SYBIL_ENGRAM=1 + DSV41_SOURCE=<model_dir>: optionally hooks
  sglang.srt.layers.engram with librow_store.so (fallback when native SGLang
  host-RAM Engram cannot be used).
"""
import ctypes
import importlib.abc
import importlib.machinery
import os
import platform
import sys


# AutoDL's Conda Python 3.12 is compiled against an older glibc sysroot that
# omits os.memfd_create even though Linux >= 3.17 kernels support SYS_memfd_create.
# SGLang's native shared host-RAM Engram table (_HostTable._open_shared_fd) calls
# os.memfd_create(), so polyfill it via libc syscall when absent.
if sys.platform == "linux" and not hasattr(os, "memfd_create"):
    _arch = platform.machine()
    _SYS_MEMFD_CREATE = {"x86_64": 319, "aarch64": 279}.get(_arch)
    if _SYS_MEMFD_CREATE is not None:
        _libc = ctypes.CDLL("libc.so.6", use_errno=True)
        _libc.syscall.restype = ctypes.c_long

        def _memfd_create(name: str, flags: int = 0) -> int:
            raw = os.fsencode(name)
            fd = int(_libc.syscall(ctypes.c_long(_SYS_MEMFD_CREATE), ctypes.c_char_p(raw), ctypes.c_uint(flags)))
            if fd < 0:
                err = ctypes.get_errno()
                raise OSError(err, os.strerror(err))
            return fd

        os.memfd_create = _memfd_create
        if not hasattr(os, "MFD_CLOEXEC"):
            os.MFD_CLOEXEC = 1
        if not hasattr(os, "MFD_ALLOW_SEALING"):
            os.MFD_ALLOW_SEALING = 2
        if not hasattr(os, "MFD_HUGETLB"):
            os.MFD_HUGETLB = 4


class DSV41Loader(importlib.abc.Loader):
    def __init__(self, original):
        self.original = original

    def create_module(self, spec):
        return self.original.create_module(spec)

    def exec_module(self, module):
        self.original.exec_module(module)
        if module.__name__ == "sglang.srt.layers.engram":
            if os.environ.get("DSV41_USE_SYBIL_ENGRAM") == "1" and os.environ.get("DSV41_SOURCE"):
                from engram_backend import install

                install(module)
        elif module.__name__ == "sglang.srt.layers.attention.dsv4.metadata":
            cls = getattr(module, "PagedIndexerMetadata", None)
            if cls is not None and not getattr(cls, "_dsv41_sm120_patched", False):
                original = cls.__post_init__

                def post_init(self):
                    if getattr(module, "_IS_SM120", False) and getattr(self, "compress_ratio", None) in (1, 2):
                        self.force_deep_gemm_metadata = True
                    original(self)

                cls.__post_init__ = post_init
                cls._dsv41_sm120_patched = True
        elif module.__name__ == "sglang.srt.layers.attention.dsv4.v41_indexer":
            orig_make = getattr(module, "make_candidate_indexer", None)
            if orig_make is not None and not getattr(orig_make, "_dsv41_sm120_patched", False):
                def _make_candidate_indexer_sm120(
                    *,
                    token_to_kv_pool,
                    req_to_token,
                    page_size,
                    candidate_topk_blocks,
                    candidate_block_size,
                ):
                    from sglang.srt.layers.deep_gemm_wrapper.configurer import (
                        DEEPGEMM_PAGED_SPARSE_MQA_LOGITS,
                    )
                    from sglang.srt.runtime_context import get_platform

                    if get_platform().is_sm120 and not DEEPGEMM_PAGED_SPARSE_MQA_LOGITS:
                        from sglang.srt.layers.attention.dsv4.v41_indexer.dense_blocks import (
                            DenseBlocksBackend,
                        )

                        dense_blocks = DenseBlocksBackend(
                            token_to_kv_pool=token_to_kv_pool,
                            req_to_token=req_to_token,
                            candidate_topk_blocks=candidate_topk_blocks,
                            candidate_block_size=candidate_block_size,
                            use_deep_gemm_prefill=module._use_deep_gemm_prefill(),
                        )
                        return dense_blocks, dense_blocks
                    return orig_make(
                        token_to_kv_pool=token_to_kv_pool,
                        req_to_token=req_to_token,
                        page_size=page_size,
                        candidate_topk_blocks=candidate_topk_blocks,
                        candidate_block_size=candidate_block_size,
                    )

                _make_candidate_indexer_sm120._dsv41_sm120_patched = True
                module.make_candidate_indexer = _make_candidate_indexer_sm120


class DSV41Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        targets = {
            "sglang.srt.layers.attention.dsv4.metadata",
            "sglang.srt.layers.attention.dsv4.v41_indexer",
        }
        if os.environ.get("DSV41_USE_SYBIL_ENGRAM") == "1" and os.environ.get("DSV41_SOURCE"):
            targets.add("sglang.srt.layers.engram")
        if fullname not in targets:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is not None:
            spec.loader = DSV41Loader(spec.loader)
        return spec


if os.environ.get("DSV41_SM120_PATCH", "1") == "1":
    sys.meta_path.insert(0, DSV41Finder())
