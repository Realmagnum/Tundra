// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// include/strata/core/rtx30_firstuse.hpp - PR 2 first-use & startup latency policy for discrete NVIDIA sm_86
// (RTX 30 / RTX A-series) under STRATA_RTX30_Q4=1 / STRATA_RTX30_Q4_EXACT=1.
//
// Everything here is OFF by default (returns false / 0 with zero side effects when STRATA_RTX30_Q4 and
// STRATA_RTX30_Q4_EXACT are unset or STRATA_RTX30_Q4=0).
//
// Two exact-safe improvements proven on RTX 3090 (sm_86, CUDA 12.8, driver 595.99.02, UD-Q4_K_XL):
//   1. CUDA_MODULE_LOADING=LAZY + explicit 48 MiB lazy-module headroom (STRATA_RTX30_LAZY_MODULES, default on
//      when STRATA_RTX30_Q4 is active; explicit user CUDA_MODULE_LOADING always wins):
//      EAGER preloads ~307 MiB of unused kernels before expert-cache sizing, whereas LAZY loads only ~50 MiB
//      across 4K/16K prefill + all 5 captured decode graphs. Adding 48 MiB of explicit headroom keeps free VRAM
//      above the 512 MiB driver-paging floor while reclaiming ~259 MiB (+127 resident experts on UD-Q4_K_XL)
//      with zero first-use TTFT penalty.
//   2. Synchronous cuBLAS GEMM warm-up before expert-arena cudaHostRegister (STRATA_RTX30_SYNC_WARM, default on
//      when STRATA_RTX30_Q4 is active on validated sm_86):
//      Running warm_gemm_libraries() concurrently on g_warm_thr while cudaHostRegister pins the 20 GiB arena
//      contends on the CUDA driver lock, stretching warm_gemm_libraries from ~0.2 s to 9.3-19.6 s and inflating
//      process-to-ready by 5-15 s. Running it synchronously right before cudaHostRegister eliminates the stall.
#pragma once

#include "strata/core/rtx30_q4.hpp"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#if defined(_WIN32) && STRATA_RTX30_Q4_CUDA_RUNTIME
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif !defined(_WIN32) && STRATA_RTX30_Q4_CUDA_RUNTIME
#include <dlfcn.h>
#endif

namespace strata::core {

inline constexpr int64_t kRtx30LazyHeadroomDefaultMib = 48;

/// Pure helper (unit-tested without GPU): whether to set CUDA_MODULE_LOADING=LAZY before context creation.
/// Never overrides an explicit CUDA_MODULE_LOADING; respects explicit STRATA_RTX30_Q4=0 / _EXACT=0 and
/// STRATA_RTX30_LAZY_MODULES=0. In a clean environment (neither STRATA_RTX30_Q4 nor _EXACT set), enables LAZY
/// only when all visible GPUs are Ada (sm_89) and neither STRATA_SM89_PERF=0 nor STRATA_DEFAULTS=026 is set
/// (leaving sm_86 clean-env behavior untouched).
inline bool rtx30_want_lazy_modules_ex(bool cuda_runtime,
                                       const char* rtx30_q4_env,
                                       const char* rtx30_exact_env,
                                       const char* lazy_sub_env,
                                       const char* cuda_mod_loading_env,
                                       const char* sm89_perf_env,
                                       const char* defaults_env,
                                       bool all_sm89_present) noexcept {
    if (!cuda_runtime) return false;
    if (cuda_mod_loading_env != nullptr && cuda_mod_loading_env[0] != '\0') return false;
    const Rtx30Request req = rtx30_q4_resolve(rtx30_q4_env, rtx30_exact_env);
    if (req.explicit_req) {
        if (req.mode == 0) return false;
    } else {
        if (!all_sm89_present) return false;
        if (sm89_perf_env != nullptr && sm89_perf_env[0] == '0') return false;
        if (defaults_env != nullptr && std::strcmp(defaults_env, "026") == 0) return false;
    }
    if (lazy_sub_env != nullptr && lazy_sub_env[0] != '\0') {
        return rtx30_q4_env_truthy(lazy_sub_env);
    }
    return true;
}

/// Backward-compatible 5-arg pure helper (explicit-flag policy, clean env stays off).
inline bool rtx30_want_lazy_modules_from(bool cuda_runtime,
                                         const char* rtx30_q4_env,
                                         const char* rtx30_exact_env,
                                         const char* lazy_sub_env,
                                         const char* cuda_mod_loading_env) noexcept {
    return rtx30_want_lazy_modules_ex(cuda_runtime, rtx30_q4_env, rtx30_exact_env, lazy_sub_env,
                                      cuda_mod_loading_env, nullptr, nullptr, false);
}

struct Rtx30NvmlArch {
    bool probed = false;
    bool any_sm86 = false;
    bool any_sm89 = false;
    bool all_sm89 = false;
};

/// Pre-CUDA-context NVML probe (Windows nvml.dll + POSIX libnvidia-ml.so.1) so the early lazy-module
/// decision can see homogeneous sm_89 before apply_nv_defaults() runs, without creating a CUDA context.
inline Rtx30NvmlArch rtx30_nvml_probe_arch() noexcept {
    Rtx30NvmlArch out{};
#if STRATA_RTX30_Q4_CUDA_RUNTIME
    using InitFn = int (*)();
    using ShutFn = int (*)();
    using CountFn = int (*)(unsigned int*);
    using HandleFn = int (*)(unsigned int, void**);
    using CapFn = int (*)(void*, int*, int*);
#if defined(_WIN32)
    HMODULE h = LoadLibraryA("nvml.dll");
    if (!h) return out;
    auto fn_init = reinterpret_cast<InitFn>(GetProcAddress(h, "nvmlInit_v2"));
    auto fn_shut = reinterpret_cast<ShutFn>(GetProcAddress(h, "nvmlShutdown"));
    auto fn_cnt  = reinterpret_cast<CountFn>(GetProcAddress(h, "nvmlDeviceGetCount_v2"));
    auto fn_dev  = reinterpret_cast<HandleFn>(GetProcAddress(h, "nvmlDeviceGetHandleByIndex_v2"));
    auto fn_cap  = reinterpret_cast<CapFn>(GetProcAddress(h, "nvmlDeviceGetCudaComputeCapability"));
#else
    void* h = dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!h) return out;
    auto fn_init = reinterpret_cast<InitFn>(dlsym(h, "nvmlInit_v2"));
    auto fn_shut = reinterpret_cast<ShutFn>(dlsym(h, "nvmlShutdown"));
    auto fn_cnt  = reinterpret_cast<CountFn>(dlsym(h, "nvmlDeviceGetCount_v2"));
    auto fn_dev  = reinterpret_cast<HandleFn>(dlsym(h, "nvmlDeviceGetHandleByIndex_v2"));
    auto fn_cap  = reinterpret_cast<CapFn>(dlsym(h, "nvmlDeviceGetCudaComputeCapability"));
#endif
    if (fn_init && fn_cnt && fn_dev && fn_cap && fn_init() == 0) {
        unsigned int n = 0;
        if (fn_cnt(&n) == 0 && n > 0) {
            out.probed = true;
            bool all89 = true;
            for (unsigned int i = 0; i < n; ++i) {
                void* dev = nullptr;
                int maj = 0, min = 0;
                if (fn_dev(i, &dev) == 0 && fn_cap(dev, &maj, &min) == 0) {
                    if (maj == 8 && min == 6) out.any_sm86 = true;
                    if (maj == 8 && min == 9) out.any_sm89 = true;
                    else all89 = false;
                } else {
                    all89 = false;
                }
            }
            out.all_sm89 = all89;
        }
        if (fn_shut) (void) fn_shut();
    }
#if defined(_WIN32)
    FreeLibrary(h);
#else
    dlclose(h);
#endif
#endif
    return out;
}

/// Pre-CUDA-context NVML check: returns false when NVML enumerates >= 1 GPUs and NONE is sm_86 or sm_89.
inline bool rtx30_nvml_may_have_sm86() noexcept {
    const Rtx30NvmlArch a = rtx30_nvml_probe_arch();
    return !a.probed || a.any_sm86 || a.any_sm89;
}

/// Applies CUDA_MODULE_LOADING=LAZY for an already-determined runtime/GPU eligibility (unit-tested without GPU).
inline bool rtx30_apply_lazy_module_loading_for(bool cuda_runtime, bool supported_present,
                                                bool all_sm89_present = false) noexcept {
    const char* mode = std::getenv("CUDA_MODULE_LOADING");
    const char* q4 = std::getenv("STRATA_RTX30_Q4");
    const char* ex = std::getenv("STRATA_RTX30_Q4_EXACT");
    if (!rtx30_want_lazy_modules_ex(cuda_runtime, q4, ex, std::getenv("STRATA_RTX30_LAZY_MODULES"), mode,
                                    std::getenv("STRATA_SM89_PERF"), std::getenv("STRATA_DEFAULTS"),
                                    all_sm89_present)) {
        return false;
    }
    const Rtx30Request req = rtx30_q4_resolve(q4, ex);
    if (req.explicit_req && !supported_present) return false;
#if defined(_WIN32)
    return _putenv_s("CUDA_MODULE_LOADING", "LAZY") == 0;
#else
    // The policy treats an empty value as unset, but setenv(..., 0) does not.
    return setenv("CUDA_MODULE_LOADING", "LAZY", mode ? 1 : 0) == 0;
#endif
}

/// Sets CUDA_MODULE_LOADING=LAZY before the first CUDA call when STRATA_RTX30_Q4 / _EXACT is requested
/// (or on homogeneous sm_89 in a clean environment) and the caller did not explicitly set CUDA_MODULE_LOADING.
inline bool rtx30_apply_lazy_module_loading() noexcept {
#if STRATA_RTX30_Q4_CUDA_RUNTIME
    constexpr bool kCudaRt = true;
#else
    constexpr bool kCudaRt = false;
#endif
    if (!kCudaRt) return false;
    const char* mode = std::getenv("CUDA_MODULE_LOADING");
    if (mode != nullptr && mode[0] != '\0') return false;
    const char* q4 = std::getenv("STRATA_RTX30_Q4");
    const char* ex = std::getenv("STRATA_RTX30_Q4_EXACT");
    const Rtx30Request req = rtx30_q4_resolve(q4, ex);
    if (req.explicit_req && req.mode == 0) return false;
    const char* lazy_sub = std::getenv("STRATA_RTX30_LAZY_MODULES");
    if (lazy_sub != nullptr && lazy_sub[0] != '\0' && !rtx30_q4_env_truthy(lazy_sub)) return false;
    const Rtx30NvmlArch arch = rtx30_nvml_probe_arch();
    const bool supported = !arch.probed || arch.any_sm86 || arch.any_sm89;
    return rtx30_apply_lazy_module_loading_for(kCudaRt, supported, arch.probed && arch.all_sm89);
}

/// Pure helper (unit-tested without GPU): extra late-allocation headroom (MiB) reserved for lazy kernel loads.
inline int64_t rtx30_lazy_headroom_mib_from(bool sm86_active, bool rtx30_set_lazy, const char* headroom_env) noexcept {
    if (!sm86_active || !rtx30_set_lazy) return 0;
    if (headroom_env != nullptr && headroom_env[0] != '\0') {
        const int v = std::atoi(headroom_env);
        return v > 0 ? (int64_t) v : 0;
    }
    return kRtx30LazyHeadroomDefaultMib;
}

/// Extra late-allocation headroom (MiB) for expert-cache auto sizing on validated sm_86 when LAZY was applied.
inline int64_t rtx30_lazy_module_headroom_mib(int dev, bool rtx30_set_lazy) noexcept {
    if (!rtx30_set_lazy || !rtx30_q4_active(dev)) return 0;
    return rtx30_lazy_headroom_mib_from(true, true, std::getenv("STRATA_RTX30_LAZY_HEADROOM_MIB"));
}

/// Whether warm_gemm_libraries(dev) should run synchronously before expert-arena cudaHostRegister on this sm_86 GPU.
inline bool rtx30_sync_gemm_warmup_on(int dev) noexcept {
    return rtx30_q4_active(dev) && rtx30_q4_env_sub("STRATA_RTX30_SYNC_WARM", true);
}

}  // namespace strata::core
