# SPDX-License-Identifier: Apache-2.0
"""ExOffloadingConnector integration for the Metal (MLX) paged path.

The connector's FileStorage reads/writes *registered torch tensors*, while the
Metal paged KV cache lives in MLX arrays. ``MetalKVConnectorBridge`` registers
CPU torch mirror tensors and moves data between MLX and the mirrors at the
right points of the ``execute_model`` lifecycle:

- **load**: ``pre_forward`` -> ``start_load_kv`` (async file read into the
  mirrors) -> wait for completion -> mirrors -> MLX, all before the forward
  pass reads the cache.
- **save**: after the forward is evaluated, MLX -> mirrors, then
  ``post_forward`` -> ``get_finished()`` submits the async file write, which
  reads the mirrors.

Only the dense MHA layout (per-layer ``key_caches``/``value_caches``) is
supported; MLA, hybrid and TurboQuant caches raise ``NotImplementedError``.
"""

import time

import mlx.core as mx
import numpy as np
import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_MX_TO_TORCH_DTYPE = {
    mx.float16: torch.float16,
    mx.bfloat16: torch.bfloat16,
    mx.float32: torch.float32,
}


def _mx_fp16_to_numpy(arr: mx.array) -> np.ndarray:
    """Copy an MLX fp16 array into a fresh float16 numpy array.

    ``np.asarray`` on an MLX array returns a zero-copy view into MLX's
    internal buffer. Under concurrent buffer-cache reuse (the engine runs
    with ``mx.set_cache_limit``) that view can carry a stale PEP 3118 format
    string and ``np.asarray``/``torch.from_numpy`` then raise "Item size 2
    for PEP 3118 buffer format string B". Routing through float32 (a fresh
    Metal allocation + host copy) and converting back on the numpy side
    guarantees the result never aliases an MLX buffer.
    """
    mx.eval(arr)
    return np.asarray(arr.astype(mx.float32)).astype(np.float16)


def _torch_to_mx(t: torch.Tensor) -> mx.array:
    """Copy a torch tensor (CPU mirror) into an MLX array.

    torch's ``__array__`` rejects bfloat16 ("Got unsupported ScalarType
    BFloat16"), so route bfloat16 mirrors through float32 (lossless: bf16
    has 8 mantissa bits, fp32 keeps them all) and cast back in MLX.
    """
    if t.dtype == torch.bfloat16:
        return mx.array(t.float().numpy()).astype(mx.bfloat16)
    return mx.array(t.numpy())


def _contiguous_groups(block_ids: list[int]) -> list[list[int]]:
    """Split block ids into maximal runs of consecutive ids."""
    if not block_ids:
        return []
    groups: list[list[int]] = [[block_ids[0]]]
    for block_id in block_ids[1:]:
        if block_id == groups[-1][-1] + 1:
            groups[-1].append(block_id)
        else:
            groups.append([block_id])
    return groups


class MetalKVConnectorBridge:
    """CPU torch mirrors of the Metal paged KV cache blocks.

    ``tensors`` is registered with the KV connector; FileStorage reads/writes
    it. The mirrors keep the exact element layout of the MLX caches
    (``(num_blocks, block_size, kv_heads, head_dim)``, row-major), so block
    ``n`` occupies the same flat byte range in both representations.
    """

    def __init__(self, kv_cache: object) -> None:
        key_caches = getattr(kv_cache, "key_caches", None)
        value_caches = getattr(kv_cache, "value_caches", None)
        if not key_caches or not value_caches:
            raise NotImplementedError(
                "KV connector: Metal KV cache has no per-layer K/V arrays "
                "(MLA / hybrid caches are not supported)"
            )
        if getattr(kv_cache, "turboquant", False):
            raise NotImplementedError(
                "KV connector: TurboQuant KV cache is not supported"
            )
        if getattr(kv_cache, "_layout", None) is not None:
            raise NotImplementedError(
                "KV connector: layout-backed (grouped) KV cache is not supported"
            )

        self._kv_cache = kv_cache
        self.tensors: dict[str, torch.Tensor] = {}
        for i in range(len(key_caches)):
            k = key_caches[i]
            v = value_caches[i]
            if k.dtype not in _MX_TO_TORCH_DTYPE:
                raise NotImplementedError(
                    f"KV connector: unsupported MLX dtype {k.dtype}"
                )
            dtype = _MX_TO_TORCH_DTYPE[k.dtype]
            self.tensors[f"layer{i}_k"] = torch.empty(tuple(k.shape), dtype=dtype)
            self.tensors[f"layer{i}_v"] = torch.empty(tuple(v.shape), dtype=dtype)

        self._num_layers = len(key_caches)

    # MLX -> mirrors. Call after the forward pass is evaluated and before
    # the connector's save (get_finished) reads the mirrors.
    def sync_to_host(self, block_ids: list[int]) -> None:
        if not block_ids:
            return
        for group in _contiguous_groups(block_ids):
            start = group[0]
            stop = group[0] + len(group)
            for i in range(self._num_layers):
                self.tensors[f"layer{i}_k"][start:stop] = torch.from_numpy(
                    _mx_fp16_to_numpy(self._kv_cache.key_caches[i][start:stop])
                )
                self.tensors[f"layer{i}_v"][start:stop] = torch.from_numpy(
                    _mx_fp16_to_numpy(self._kv_cache.value_caches[i][start:stop])
                )

    # mirrors -> MLX. Call after load completion and before the forward pass.
    def sync_to_device(self, block_ids: list[int]) -> None:
        if not block_ids:
            return
        for group in _contiguous_groups(block_ids):
            start = group[0]
            stop = group[0] + len(group)
            for i in range(self._num_layers):
                self._kv_cache.key_caches[i][start:stop] = _torch_to_mx(
                    self.tensors[f"layer{i}_k"][start:stop]
                )
                self._kv_cache.value_caches[i][start:stop] = _torch_to_mx(
                    self.tensors[f"layer{i}_v"][start:stop]
                )

    def wait_for_loads(self, load_req_ctx: list, timeout_s: float = 30.0) -> None:
        """Block until every load request's file read has completed."""
        pending = [ctx for ctx in load_req_ctx if ctx.exkvcache.block_ids]
        if not pending:
            return

        from vllm.distributed.kv_transfer import get_kv_transfer_group

        worker = get_kv_transfer_group().connector_worker
        # The io_loop thread appends to _finished_load_req_ids; get_finished()
        # (which consumes it) only runs later in post_forward, so a plain
        # poll here cannot miss or steal completions.
        deadline = time.monotonic() + timeout_s
        while True:
            finished = worker._finished_load_req_ids
            if all(ctx.request_id in finished for ctx in pending):
                break
            if time.monotonic() > deadline:
                raise TimeoutError(
                    "KV connector: load did not complete within "
                    f"{timeout_s:.0f}s ({[c.request_id for c in pending]})"
                )
            time.sleep(0.01)

        for ctx in pending:
            self.sync_to_device(ctx.exkvcache.block_ids)
