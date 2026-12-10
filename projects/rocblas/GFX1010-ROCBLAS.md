# rocBLAS for gfx1010 (RX 5700 XT) — from-source build notes

**Status: working, verified end to end.** Stock PyTorch matmul runs on an
RX 5700 XT through a rocBLAS built from this source tree. Upstream ships no
gfx1010 Tensile library with ROCm 7.2.4, so the stock install aborts on this
card; building from source closes that gap. **No upstream source files were
modified** — the tree this was built from is byte-identical to
`ROCm/rocm-libraries` at commit `a834f960`. This branch exists to document
the recipe and carry the one adapted data file our work produced.

Full test record (300 tests, every script included):
https://github.com/coryord15-ship-it/rx5700xt-rocm

## Environment

- Ubuntu 24.04.5, kernel 7.0.0-44-generic, in-tree amdgpu driver
- ROCm 7.2.4
- GPU: Radeon RX 5700 XT (gfx1010, Navi 10, PCI ID 731f)
- Source: this repository at `a834f960`, `projects/rocblas`

## The two things that block a naive build

1. **Compiler.** Configure with `amdclang++`. A configure driven by the
   system default `c++` (g++) fails the `COMPILER_HAS_TARGET_ID_gfx1010`
   check and never targets the card. This was the single root cause behind
   most of our early failed configures.
2. **msgpack.** `libmsgpack-cxx-dev` must be installed or configure stops
   partway. With those two fixed, configure completes and reports building
   for GPU target gfx1010. (For the record: gfx1010 is *not* on
   `ROCBLAS_TENSILE_ARCH_SKIPLIST` — the default skiplist is only
   `gfx1250-strict;gfx1251`.)

## Recipe

Configure the rocBLAS project with:

- C++ compiler: `amdclang++` from the ROCm 7.2.4 install
- GPU target list including `gfx1010`
- Install prefix set to a **side prefix** (we used
  `~/rocblas-gfx1010-install`). Nothing is written into `/opt/rocm`; the
  stock install stays untouched, and consumers opt in via library path.

The build compiles clean (204 s on a Ryzen 9 9900X3D for the final chunk)
and the install tree contains **112 gfx1010 Tensile library files** —
the library whose absence kills the stock stack on this card.

## Verification (from the test record linked above)

- GEMM smoke test, exact: 512³ maxerr 0, bad=0; 1024³ at 4,589 GFLOPS.
  (An earlier "garbage results" scare was a bug in our own smoke harness —
  an unsigned `size_t` fill underflow — not in the library. The library
  computed correctly on the garbage it was handed.)
- **Stock PyTorch 2.9.1 matmul on the RX 5700 XT**: 64³ maxerr 7.1e-06,
  512³ maxerr 9.8e-05, 1024³ at 4,386 GFLOPS, with `ldd` proving
  `libtorch_hip` resolves to the side-prefix `librocblas`.
- llama.cpp HIP backend, 35B MoE model at `-ngl 8` on the 5700 XT:
  generates correctly (16.8 tok/s generation).
- llama.cpp RPC over HIP across a 9070 XT + 5700 XT pair: works
  (19.2 tok/s generation on the same 35B model).

## The adapted Tensile logic file

`library/src/blas3/Tensile/Logic/asm_full/navi10/navi10_Cijk_Ailk_Bjlk_SB.yaml`
(on this branch) is a gfx1010 logic file adapted from the in-tree navi21
logic. It was produced by the adaptation scripts published in the
rx5700xt-rocm repository (`scripts/20261210-0245-l4-tensile-adapt1.py`,
`scripts/20261210-0249-l4-tensile-adapt2.py`) and used by our standalone
Tensile generation work, which produced a 262-file gfx1010 library that
loads via `hipModuleLoad`. It is included as the starting point for
in-tree gfx1010 support; the from-source build above generated its own
working library through Tensile's normal path once the target was
enabled.

## License

Upstream code remains under its original licenses (see the tree). Our
build notes above are MIT, matching the rx5700xt-rocm repository.
