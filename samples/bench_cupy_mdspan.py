# SPDX-FileCopyrightText: Copyright (c) <2025> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""
Benchmark: CuPy array kernel argument preparation overhead.

Compares DLPack (default) vs mdspan path for CuPy arrays passed to cuTile launch().

Usage:
    # Default DLPack path:
    python samples/bench_cupy_mdspan.py

    # mdspan path:
    CUTILE_CUPY_MDSPAN=1 python samples/bench_cupy_mdspan.py
"""

import os
import time
import cupy as cp
import cuda.tile as ct


@ct.kernel
def vector_add(a, b, c, tile_size: ct.Constant[int]):
    pid = ct.bid(0)
    a_tile = ct.load(a, index=(pid,), shape=(tile_size,))
    b_tile = ct.load(b, index=(pid,), shape=(tile_size,))
    ct.store(c, index=(pid,), tile=a_tile + b_tile)


def bench_launch(stream, grid, kernel, args, warmup=50, repeat=500):
    """Time repeated launch() calls, measuring host-side overhead."""
    # Warmup: compile kernel + fill caches
    for _ in range(warmup):
        ct.launch(stream, grid, kernel, args)
    cp.cuda.Device().synchronize()

    # Timed region
    t = 0.
    for _ in range(repeat):
        t0 = time.perf_counter()
        ct.launch(stream, grid, kernel, args)
        t1 = time.perf_counter()
        t += t1 - t0
        cp.cuda.Device().synchronize()

    return t / repeat


def diagnose_mdspan(arr, label):
    """Print mdspan buffer contents for debugging."""
    import ctypes
    m = arr.mdspan(index_type=cp.int32)
    ptr_val = m.ptr
    ndim = arr.ndim
    buf_size = 8 + ndim * 2 * 4  # sizeof(void*) + ndim * 2 * sizeof(int32)
    buf = (ctypes.c_char * buf_size).from_address(ptr_val)
    raw = bytes(buf)
    import struct
    data_ptr = struct.unpack_from('P', raw, 0)[0]
    shapes = [struct.unpack_from('i', raw, 8 + i*4)[0] for i in range(ndim)]
    strides = [struct.unpack_from('i', raw, 8 + ndim*4 + i*4)[0] for i in range(ndim)]
    cai_ptr = arr.__cuda_array_interface__['data'][0]
    print(f"  {label}: mdspan.ptr={hex(ptr_val)}, data_ptr={hex(data_ptr)}, "
          f"shape={shapes}, stride={strides}, CAI_ptr={hex(cai_ptr)}, "
          f"match={'YES' if data_ptr == cai_ptr else 'NO'}")


def main():
    mode = "mdspan" if os.environ.get("CUTILE_CUPY_MDSPAN") == "1" else "dlpack"
    print(f"Mode: {mode}")
    print(f"CuPy version: {cp.__version__}")
    print()

    vector_size = 2**12
    tile_size = 2**4
    grid = (ct.cdiv(vector_size, tile_size), 1, 1)
    stream = cp.cuda.get_current_stream()

    rng = cp.random.default_rng(42)

    # --- 1D arrays (3 array args) ---
    a1 = rng.random(vector_size, dtype=cp.float32)
    b1 = rng.random(vector_size, dtype=cp.float32)
    c1 = cp.zeros_like(a1)
    args_1d = (a1, b1, c1, tile_size)

    if mode == "mdspan":
        print("Diagnostics:")
        diagnose_mdspan(a1, "a1")
        diagnose_mdspan(b1, "b1")
        diagnose_mdspan(c1, "c1")
        print()

    # Correctness check
    ct.launch(stream, grid, vector_add, args_1d)
    cp.cuda.Device().synchronize()
    expected = cp.asnumpy(a1) + cp.asnumpy(b1)
    import numpy as np
    np.testing.assert_allclose(cp.asnumpy(c1), expected, rtol=1e-5)
    print("Correctness: PASS")

    # Benchmark
    for repeat in [500, 2000, 10000]:
        us = bench_launch(stream, grid, vector_add, args_1d,
                          warmup=100, repeat=repeat) * 1e6
        print(f"  1D vec_add  repeat={repeat:>6d}  {us:8.2f} us/launch")

    # --- 2D arrays (3 array args) ---
    rows, cols = 256, 16
    tile_size_2d = 16
    grid_2d = (ct.cdiv(rows * cols, tile_size_2d), 1, 1)
    a2 = rng.random(rows * cols, dtype=cp.float32)
    b2 = rng.random(rows * cols, dtype=cp.float32)
    c2 = cp.zeros_like(a2)
    args_2d = (a2, b2, c2, tile_size_2d)

    for repeat in [500, 2000, 10000]:
        us = bench_launch(stream, grid_2d, vector_add, args_2d,
                          warmup=100, repeat=repeat) * 1e6
        print(f"  2D-flat     repeat={repeat:>6d}  {us:8.2f} us/launch")

    print()
    print("Done.")


if __name__ == "__main__":
    main()
