# SPDX-FileCopyrightText: Copyright (c) <2025> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""
Benchmark: CuPy array kernel argument preparation overhead.

Compares DLPack (default) vs mdspan vs tile_arg paths for CuPy arrays
passed to cuTile launch().

Usage:
    # Default DLPack path:
    python samples/bench_cupy_mdspan.py

    # mdspan path:
    CUTILE_CUPY_MDSPAN=1 python samples/bench_cupy_mdspan.py

    # tile_arg path:
    CUTILE_CUPY_TILE_ARG=1 python samples/bench_cupy_mdspan.py
"""

import os
import time
import numpy as np
import cupy as cp
import cuda.tile as ct


@ct.kernel
def add_1d(a, b, c, ts: ct.Constant[int]):
    pid = ct.bid(0)
    at = ct.load(a, index=(pid,), shape=(ts,))
    bt = ct.load(b, index=(pid,), shape=(ts,))
    ct.store(c, index=(pid,), tile=at + bt)


@ct.kernel
def add_2d(a, b, c, t0: ct.Constant[int], t1: ct.Constant[int]):
    i = ct.bid(0)
    j = ct.bid(1)
    at = ct.load(a, index=(i, j), shape=(t0, t1))
    bt = ct.load(b, index=(i, j), shape=(t0, t1))
    ct.store(c, index=(i, j), tile=at + bt)


@ct.kernel
def add_3d(a, b, c,
           t0: ct.Constant[int], t1: ct.Constant[int], t2: ct.Constant[int]):
    i = ct.bid(0)
    j = ct.bid(1)
    k = ct.bid(2)
    at = ct.load(a, index=(i, j, k), shape=(t0, t1, t2))
    bt = ct.load(b, index=(i, j, k), shape=(t0, t1, t2))
    ct.store(c, index=(i, j, k), tile=at + bt)


def bench_launch(stream, grid, kernel, args, warmup=50, repeat=500):
    for _ in range(warmup):
        ct.launch(stream, grid, kernel, args)
    cp.cuda.Device().synchronize()

    t = 0.
    for _ in range(repeat):
        t0 = time.perf_counter()
        ct.launch(stream, grid, kernel, args)
        t1 = time.perf_counter()
        t += t1 - t0
        cp.cuda.Device().synchronize()
    return t / repeat


def check_correctness(stream, grid, kernel, args, a, b, c, label):
    c[:] = 0
    ct.launch(stream, grid, kernel, args)
    cp.cuda.Device().synchronize()
    np.testing.assert_allclose(cp.asnumpy(c), cp.asnumpy(a) + cp.asnumpy(b),
                               rtol=1e-5)
    print(f"  {label}: PASS")


def bench_case(label, stream, grid, kernel, args, repeats=(500, 2000, 10000)):
    for repeat in repeats:
        us = bench_launch(stream, grid, kernel, args,
                          warmup=100, repeat=repeat) * 1e6
        print(f"  {label:20s} repeat={repeat:>6d}  {us:8.2f} us/launch")


def main():
    if os.environ.get("CUTILE_CUPY_TILE_ARG") == "1":
        mode = "tile_arg"
    elif os.environ.get("CUTILE_CUPY_MDSPAN") == "1":
        mode = "mdspan"
    else:
        mode = "dlpack"
    print(f"Mode: {mode}")
    print(f"CuPy version: {cp.__version__}")
    print()

    stream = cp.cuda.get_current_stream()
    rng = cp.random.default_rng(42)

    # --- 1D contiguous ---
    n = 4096
    ts1 = 16
    a1 = rng.random(n, dtype=cp.float32)
    b1 = rng.random(n, dtype=cp.float32)
    c1 = cp.zeros_like(a1)
    grid1 = (ct.cdiv(n, ts1), 1, 1)
    args1 = (a1, b1, c1, ts1)

    # --- 1D non-contiguous (stride=2) ---
    a1_full = rng.random(n * 2, dtype=cp.float32)
    b1_full = rng.random(n * 2, dtype=cp.float32)
    c1_full = cp.zeros(n * 2, dtype=cp.float32)
    a1s, b1s, c1s = a1_full[::2], b1_full[::2], c1_full[::2]
    args1s = (a1s, b1s, c1s, ts1)

    # --- 2D contiguous ---
    rows, cols = 64, 64
    t2 = (8, 8)
    a2 = rng.random((rows, cols), dtype=cp.float32)
    b2 = rng.random((rows, cols), dtype=cp.float32)
    c2 = cp.zeros_like(a2)
    grid2 = (ct.cdiv(rows, t2[0]), ct.cdiv(cols, t2[1]), 1)
    args2 = (a2, b2, c2, t2[0], t2[1])

    # --- 2D non-contiguous (stride=2 on both dims) ---
    a2_full = rng.random((rows * 2, cols * 2), dtype=cp.float32)
    b2_full = rng.random((rows * 2, cols * 2), dtype=cp.float32)
    c2_full = cp.zeros((rows * 2, cols * 2), dtype=cp.float32)
    a2s, b2s, c2s = a2_full[::2, ::2], b2_full[::2, ::2], c2_full[::2, ::2]
    args2s = (a2s, b2s, c2s, t2[0], t2[1])

    # --- 3D contiguous ---
    d0, d1, d2 = 16, 16, 16
    t3 = (4, 4, 4)
    a3 = rng.random((d0, d1, d2), dtype=cp.float32)
    b3 = rng.random((d0, d1, d2), dtype=cp.float32)
    c3 = cp.zeros_like(a3)
    grid3 = (ct.cdiv(d0, t3[0]), ct.cdiv(d1, t3[1]), ct.cdiv(d2, t3[2]))
    args3 = (a3, b3, c3, t3[0], t3[1], t3[2])

    # --- 3D non-contiguous (stride=2 on all dims) ---
    a3_full = rng.random((d0 * 2, d1 * 2, d2 * 2), dtype=cp.float32)
    b3_full = rng.random((d0 * 2, d1 * 2, d2 * 2), dtype=cp.float32)
    c3_full = cp.zeros((d0 * 2, d1 * 2, d2 * 2), dtype=cp.float32)
    a3s = a3_full[::2, ::2, ::2]
    b3s = b3_full[::2, ::2, ::2]
    c3s = c3_full[::2, ::2, ::2]
    args3s = (a3s, b3s, c3s, t3[0], t3[1], t3[2])

    # --- Correctness ---
    print("Correctness:")
    check_correctness(stream, grid1, add_1d, args1, a1, b1, c1, "1D contig")
    check_correctness(stream, grid1, add_1d, args1s, a1s, b1s, c1s,
                      "1D stride=2")
    check_correctness(stream, grid2, add_2d, args2, a2, b2, c2, "2D contig")
    check_correctness(stream, grid2, add_2d, args2s, a2s, b2s, c2s,
                      "2D stride=2")
    check_correctness(stream, grid3, add_3d, args3, a3, b3, c3, "3D contig")
    check_correctness(stream, grid3, add_3d, args3s, a3s, b3s, c3s,
                      "3D stride=2")
    print()

    # --- Benchmarks ---
    print("Benchmarks:")
    bench_case("1D contig", stream, grid1, add_1d, args1)
    bench_case("1D stride=2", stream, grid1, add_1d, args1s)
    bench_case("2D contig", stream, grid2, add_2d, args2)
    bench_case("2D stride=2", stream, grid2, add_2d, args2s)
    bench_case("3D contig", stream, grid3, add_3d, args3)
    bench_case("3D stride=2", stream, grid3, add_3d, args3s)
    print()
    print("Done.")


if __name__ == "__main__":
    main()
