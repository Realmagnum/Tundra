# Tundra AD106 (`sm_89`) Optimizations for RTX 4060 Ti 16 GB + Alder Lake

Fork branch: `Realmagnum/Tundra` (`ad106-sm89-opt`), based on `alesha-pro/Tundra` v0.1.0 (`ea68b7c7`).
Target hardware (`srv-test`): Windows 11 Pro, Intel Core i5-12500 (Alder Lake 6P/12T, AVX2 + AVX-VNNI), 64 GB RAM, NVIDIA RTX 4060 Ti 16 GB (AD106, `sm_89`, 34 SMs, 128-bit 288 GB/s, 32 MiB L2, PCIe 4.0 x8), CUDA 12.8.93.

## What Changed in the Fork

1. **Native `sm_89` build preset (`engine/CMakePresets.json`: `ada-89`)**
   - Compiles native `89-real` SASS (instead of `ampere-first`'s `86-real`), `STRATA_GEOMETRY=q4_lite`, `STRATA_WINDOW_MAX_T=16` (unlocks 12–16 token lookup/verify windows for DFlash2 and MTP4), `STRATA_PORTABLE=OFF`, `STRATA_HAVE_AVXVNNI_INTRINSICS=1`.
2. **Restored default `--lookup-max-t 12` for wide CUDA builds (`engine/include/strata/core/lookup_default.hpp`, `engine/src/program/generate.cpp`)**
   - Upstream restricted default `--lookup-max-t 12` to `narrow_window` (`STRATA_WINDOW_MAX_T=8`), silently disabling 12-token lookup windows on 16-row CUDA builds. Adding a backend-scoped `cuda_wide_window` flag (leaving HIP 16-row and Metal builds at `0`) restored MTP4 `code-edit` from `243.4` → **`316.8 tok/s`**.
3. **Bit-exact `STRATA_RTX30_Q4_EXACT=1` unlocked for `sm_89` (`rtx30_q4.hpp`, `rtx30_firstuse.hpp`, `nv_defaults.cpp`)**
   - Widened `rtx30_card_props_ok` and NVML guard to `major == 8 && (minor == 6 || minor == 9)`.
   - Enabled `STRATA_RTX30_Q4_EXACT=1` by default on `Ada` (gives auto `CUDA_MODULE_LOADING=LAZY`, synchronous cuBLAS warmup `1002 ms -> 111–141 ms`, `GRAPH_PRIO`, `DF_PLE`, `Rtx30SpecSelector`, without lossy fast-mode logit drift).
4. **Fixed 247K 2-pass regression & added Alder Lake AVX-VNNI (`engine/src/core/nv_defaults.cpp`)**
   - Disabled `STRATA_PF_GEMM_W8A8=1` from `Ada` defaults (eliminates greedy reasoning divergence at 247K that triggered a 2nd full prefill pass: **167.97 s → 92.91 s**).
   - Enabled `STRATA_CPU_IQ_ALL_EXACT1=1` on `Ada` (routes single-token `IQ3_XXS` CPU misses to `vnni::gu_ggml_one<18>` AVX-VNNI on Alder Lake).
   - Extended `adapt_fetch_default_card` on `sm_89` up to 16 GiB.
5. **AD106 32 MiB L2 & calibrated `MMVQ_IL` tables (`engine/src/kernels/cuda/native_mmvq.cu`)**
   - Relaxed `ad102_b6_on()` from AD102-only (`114 SMs / 72 MiB L2`) to `sm_89` with `l2CacheSize >= 30 MiB`.
   - Baked AD106 `mmvq_il_parity --bench --emit-table` cells for `Q4_K`/`Q5_K`/`Q6_K`/`Q3_K` into separate `kIlRows_89_ad106` / `kIlRows58_89_ad106` tables under key `890` (`sm_89 && sms <= 36`), preserving original `kIlRows_89` / `kIlRows58_89` for 4070/4080/4090.

## Build Command (Windows VS 2022 + CUDA 12.8)

```powershell
cmake -S engine -B build-sm89 -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_NATIVE_EXPERTS=ON `
  -DSTRATA_GEOMETRY=q4_lite -DCMAKE_CUDA_ARCHITECTURES="89-real" `
  -DSTRATA_WINDOW_MAX_T=16 -DSTRATA_PORTABLE=OFF -DSTRATA_Q6K_EXPERTS=ON
cmake --build build-sm89 --target strata -j 6
```

Recommended runtime profile settings on 16 GB VRAM + 64 GB RAM:
- `CUDA_MODULE_LOADING=LAZY` (reclaims ~250 MiB VRAM → +150–320 resident experts)
- `--expert-profile qwen4_strp_ranks.bin` (replaces uniform `2d2b771d...` profile)
- `--expert-cache auto` + `--resident-budget-gib 12` + `--ple-io ram` + `--kv-resident 16384` (for 256K DFlash2)

## Verified Results on `srv-test` (`Swift-Qwen4-35B-A3B` IQ3_XXS)

Packaged runtime: `D:\AI\runtimes\tundra-sm89-opt\tundra.exe` (SHA-256 `65FBA95097EDA8ADAC3DDF7346F842EF40255E702334B3913D5A30D80E490292`).

| Workload | Strata (baseline) | Tundra v0.1.0 (`sm_86`) | **Tundra `sm_89` fork** | Change vs v0.1.0 |
|---|---:|---:|---:|---:|
| **247K MTP4** (`steps-full.json`) | 93.75 s (99.8 tok/s, 1 pass) | 167.97 s (106.7 tok/s, 2 passes) | **92.91 s (110.6 tok/s, 1 pass)** | **−44.7% wall (eliminates 2nd pass; −0.9% vs Strata) / +3.7% decode** |
| **52K MTP4** (`steps-64k.json`) | 20.16 s (100.7 tok/s, 454 tok) | 17.09 s (110.2 tok/s, 300 tok) | **19.32 s (113.7 tok/s, 462 tok)** | **+13.0% wall (300→462 tok; −4.2% vs Strata) / +3.2% decode** |
| **DFlash2 Agent total** (`steps-agent.json`) | 56.77 s | 42.69 s | **35.09 s** | **−17.8% (−38.2% vs Strata)** |
| — Python (`code-edit`, 4739 tok) | 21.14 s (301.7 tok/s) | 21.39 s (299.7 tok/s) | **15.67 s (340.8 tok/s)** | **−26.7% wall / +13.7% decode** |
| — JSON (`json-write`, 5140 tok, valid JSON) | 31.99 s (216.4 tok/s) | 17.97 s (319.0 tok/s) | **16.44 s (346.4 tok/s)** | **−8.5% wall / +8.6% decode** |
| — Diff (`diff-edit`, 263 tok) | 3.64 s (151.5 tok/s) | 3.32 s (178.3 tok/s) | **2.99 s (190.3 tok/s)** | **−9.9% wall / +6.7% decode** |
| **MTP4 Agent total** (`steps-agent.json`) | 60.84 s | 49.52 s | **45.21 s** | **−8.7% (−25.7% vs Strata)** |
| — Python (`code-edit`, 4739 tok) | 20.93 s (249.2 tok/s) | 19.19 s (274.4 tok/s) | **16.77 s (316.8 tok/s)** | **−12.6% wall / +15.5% decode** |
| — JSON (`json-write`, 6295 tok, valid JSON) | 36.77 s (180.0 tok/s) | 27.53 s (243.7 tok/s) | **25.23 s (268.5 tok/s)** | **−8.4% wall / +10.2% decode** |
| — Diff (`diff-edit`) | 3.14 s (147.8 tok/s) | 2.79 s (170.1 tok/s) | **3.21 s (189.8 tok/s, 276 tok)** | **+15.1% wall (+0.42 s) / +11.6% decode** |
| **Quality (`steps-quality.json`, `score.py`)** | 5/6 PASS (12.3 s) | 5/6 PASS (12.6 s) | **5/6 PASS (9.7 s)** | **−23.0% wall, identical 5/6 score** |
