// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// src/core/rtx30_firstuse_test.cpp - CPU-only unit test for rtx30_firstuse.hpp (PR 2).
#include "strata/core/rtx30_firstuse.hpp"
#include "strata/hy4flash_gguf/engine.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

void set_env_var(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value != nullptr) {
        setenv(name, value, 1);
    } else {
        unsetenv(name);
    }
#endif
}

bool env_equals(const char* name, const char* expected) {
    const char* got = std::getenv(name);
    if (expected == nullptr) return got == nullptr;
    return got != nullptr && std::strcmp(got, expected) == 0;
}

}  // namespace

int main() {
    using namespace strata::core;

    // Default OFF: zero behavior change when STRATA_RTX30_Q4 and _EXACT are unset or 0.
    check(!rtx30_want_lazy_modules_from(true, nullptr, nullptr, nullptr, nullptr), "unset stays off");
    check(!rtx30_want_lazy_modules_from(true, "0", nullptr, nullptr, nullptr), "q4=0 stays off");
    check(!rtx30_want_lazy_modules_from(true, "0", "1", nullptr, nullptr), "q4=0 overrides exact=1");

    // Non-CUDA runtime (HIP / SYCL / Metal / CPU) never activates.
    check(!rtx30_want_lazy_modules_from(false, "1", nullptr, nullptr, nullptr), "non-cuda stays off");
    check(!rtx30_want_lazy_modules_from(false, "1", "1", nullptr, nullptr), "non-cuda exact stays off");

    // Explicit CUDA_MODULE_LOADING always wins over STRATA_RTX30_Q4.
    check(!rtx30_want_lazy_modules_from(true, "1", nullptr, nullptr, "EAGER"), "explicit EAGER wins");
    check(!rtx30_want_lazy_modules_from(true, "1", "1", nullptr, "LAZY"), "explicit LAZY untouched");

    // Sub-switch STRATA_RTX30_LAZY_MODULES=0 disables it cleanly.
    check(!rtx30_want_lazy_modules_from(true, "1", nullptr, "0", nullptr), "sub-switch 0 disables");
    check(!rtx30_want_lazy_modules_from(true, "1", "1", "false", nullptr), "sub-switch false disables");

    // Enabled in both fast (STRATA_RTX30_Q4=1) and exact (STRATA_RTX30_Q4_EXACT=1) modes.
    check(rtx30_want_lazy_modules_from(true, "1", nullptr, nullptr, nullptr), "fast mode enables LAZY");
    check(rtx30_want_lazy_modules_from(true, "1", "1", nullptr, nullptr), "exact mode enables LAZY");
    check(rtx30_want_lazy_modules_from(true, nullptr, "1", nullptr, nullptr), "exact alone enables LAZY");

    // Lazy module headroom math.
    check(rtx30_lazy_headroom_mib_from(false, true, nullptr) == 0, "inactive card gets 0 headroom");
    check(rtx30_lazy_headroom_mib_from(true, false, nullptr) == 0, "non-lazy gets 0 headroom");
    check(rtx30_lazy_headroom_mib_from(true, true, nullptr) == kRtx30LazyHeadroomDefaultMib, "default 48 MiB headroom");
    check(rtx30_lazy_headroom_mib_from(true, true, "64") == 64, "env override 64 MiB");
    check(rtx30_lazy_headroom_mib_from(true, true, "0") == 0, "env override 0 MiB");
    check(rtx30_lazy_headroom_mib_from(true, true, "-10") == 0, "negative clamped to 0");

    // CPU-only build: runtime helpers refuse cleanly and return false / 0.
    check(!rtx30_apply_lazy_module_loading(), "cpu build apply_lazy returns false");
    check(rtx30_lazy_module_headroom_mib(0, true) == 0, "cpu build headroom returns 0");
    check(!rtx30_sync_gemm_warmup_on(0), "cpu build sync_warmup returns false");

    // End-to-end env application helper (independent of host GPU presence).
    set_env_var("STRATA_RTX30_Q4", nullptr);
    set_env_var("STRATA_RTX30_Q4_EXACT", "1");
    set_env_var("STRATA_RTX30_LAZY_MODULES", nullptr);
    set_env_var("CUDA_MODULE_LOADING", nullptr);
    using strata::hy4_flash::ScopedEagerCudaModules;
    {
        ScopedEagerCudaModules session;
        check(env_equals("CUDA_MODULE_LOADING", "EAGER"), "Hy4 session sets EAGER");
        { ScopedEagerCudaModules worker; }
        check(env_equals("CUDA_MODULE_LOADING", "EAGER"), "nested worker preserves session EAGER");
    }
    check(env_equals("CUDA_MODULE_LOADING", nullptr), "Hy4 session restores unset mode");
    check(rtx30_apply_lazy_module_loading_for(true, true), "exact=1 sets LAZY on sm_86");
    check(env_equals("CUDA_MODULE_LOADING", "LAZY"), "CUDA_MODULE_LOADING becomes LAZY");
    {
        ScopedEagerCudaModules session;
        check(env_equals("CUDA_MODULE_LOADING", "LAZY"), "Hy4 respects explicit LAZY");
    }
    check(env_equals("CUDA_MODULE_LOADING", "LAZY"), "Hy4 leaves LAZY intact");
    set_env_var("CUDA_MODULE_LOADING", "");
    {
        ScopedEagerCudaModules session;
        check(env_equals("CUDA_MODULE_LOADING", "EAGER"), "empty mode defaults to EAGER on Hy4");
    }
#if !defined(_WIN32)
    check(env_equals("CUDA_MODULE_LOADING", ""), "Hy4 restores an empty POSIX value");
#endif
    check(rtx30_apply_lazy_module_loading_for(true, true), "empty mode allows LAZY on sm_86");
    check(env_equals("CUDA_MODULE_LOADING", "LAZY"), "empty mode is replaced, not just reported");

    // Pre-existing CUDA_MODULE_LOADING=EAGER (explicit user value or stray ctor) blocks LAZY.
    set_env_var("CUDA_MODULE_LOADING", "EAGER");
    { ScopedEagerCudaModules session; }
    check(!rtx30_apply_lazy_module_loading_for(true, true), "pre-existing EAGER blocks LAZY");
    check(env_equals("CUDA_MODULE_LOADING", "EAGER"), "pre-existing EAGER is preserved");

    // Non-sm_86 host leaves CUDA_MODULE_LOADING unset.
    set_env_var("CUDA_MODULE_LOADING", nullptr);
    check(!rtx30_apply_lazy_module_loading_for(true, false), "non-sm_86 skips LAZY");
    check(env_equals("CUDA_MODULE_LOADING", nullptr), "non-sm_86 leaves env unset");

    // Sub-switch STRATA_RTX30_LAZY_MODULES=0 disables LAZY even with EXACT=1.
    set_env_var("STRATA_RTX30_LAZY_MODULES", "0");
    check(!rtx30_apply_lazy_module_loading_for(true, true), "sub-switch 0 skips LAZY");
    check(env_equals("CUDA_MODULE_LOADING", nullptr), "sub-switch 0 leaves env unset");
    set_env_var("STRATA_RTX30_LAZY_MODULES", nullptr);
    set_env_var("STRATA_RTX30_Q4_EXACT", nullptr);

    // Clean-env early decision: homogeneous sm_89 enables LAZY; sm_86 / mixed / off-switches stay off.
    check(rtx30_want_lazy_modules_ex(true, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, true),
          "clean env on homogeneous sm_89 enables LAZY");
    check(!rtx30_want_lazy_modules_ex(true, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, false),
          "clean env on sm_86 or mixed GPUs keeps LAZY off");
    check(!rtx30_want_lazy_modules_ex(true, nullptr, nullptr, nullptr, nullptr, "0", nullptr, true),
          "STRATA_SM89_PERF=0 disables clean-env sm_89 LAZY");
    check(!rtx30_want_lazy_modules_ex(true, nullptr, nullptr, nullptr, nullptr, nullptr, "026", true),
          "STRATA_DEFAULTS=026 disables clean-env sm_89 LAZY");
    check(!rtx30_want_lazy_modules_ex(true, "0", nullptr, nullptr, nullptr, nullptr, nullptr, true),
          "explicit STRATA_RTX30_Q4=0 disables sm_89 LAZY");
    check(!rtx30_want_lazy_modules_ex(true, nullptr, "0", nullptr, nullptr, nullptr, nullptr, true),
          "explicit STRATA_RTX30_Q4_EXACT=0 disables sm_89 LAZY");
    check(!rtx30_want_lazy_modules_ex(true, nullptr, nullptr, "0", nullptr, nullptr, nullptr, true),
          "explicit STRATA_RTX30_LAZY_MODULES=0 disables sm_89 LAZY");
    check(!rtx30_want_lazy_modules_ex(true, nullptr, nullptr, nullptr, "EAGER", nullptr, nullptr, true),
          "explicit CUDA_MODULE_LOADING=EAGER wins on sm_89");
    check(rtx30_want_lazy_modules_ex(true, "1", nullptr, nullptr, nullptr, nullptr, nullptr, false),
          "explicit STRATA_RTX30_Q4=1 fast enables LAZY on sm_86");
    check(rtx30_want_lazy_modules_ex(true, nullptr, "1", nullptr, nullptr, nullptr, nullptr, false),
          "explicit STRATA_RTX30_Q4_EXACT=1 enables LAZY on sm_86");

    // End-to-end clean-env application on homogeneous sm_89 vs non-sm_89.
    set_env_var("STRATA_RTX30_Q4", nullptr);
    set_env_var("STRATA_RTX30_Q4_EXACT", nullptr);
    set_env_var("STRATA_RTX30_LAZY_MODULES", nullptr);
    set_env_var("STRATA_SM89_PERF", nullptr);
    set_env_var("STRATA_DEFAULTS", nullptr);
    set_env_var("CUDA_MODULE_LOADING", nullptr);
    check(!rtx30_apply_lazy_module_loading_for(true, true, false), "clean env on sm_86 leaves LAZY unset");
    check(env_equals("CUDA_MODULE_LOADING", nullptr), "clean env on sm_86 leaves env unset");
    check(rtx30_apply_lazy_module_loading_for(true, true, true), "clean env on homogeneous sm_89 sets LAZY");
    check(env_equals("CUDA_MODULE_LOADING", "LAZY"), "clean env on sm_89 sets CUDA_MODULE_LOADING=LAZY");
    set_env_var("CUDA_MODULE_LOADING", nullptr);
    set_env_var("STRATA_SM89_PERF", "0");
    check(!rtx30_apply_lazy_module_loading_for(true, true, true), "STRATA_SM89_PERF=0 blocks clean-env LAZY");
    check(env_equals("CUDA_MODULE_LOADING", nullptr), "STRATA_SM89_PERF=0 leaves env unset");
    set_env_var("STRATA_SM89_PERF", nullptr);

    if (g_fail != 0) {
        std::fprintf(stderr, "rtx30_firstuse_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("rtx30_firstuse_test: ok\n");
    return 0;
}
