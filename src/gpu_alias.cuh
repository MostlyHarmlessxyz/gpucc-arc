#pragma once

#include "gpu_types.cuh"

// GNU aliases usually name the C identifier. An explicit asm("...") on
// the definition can instead make the target a different assembler label.
GPUCC_INLINE int32_t tu_alias_target(const TuEnv& env, const char* src, const SymRec& alias) {
    const uint32_t len = alias.alias_len;
    if (!len) return -1;
    const char* name = tu_str_ptr(env, src, alias.alias_off);
    int32_t sid = tu_find_sym_ro(env, src, env.sym_hash, fnv1a_hash(name, len), name, len);
    if (sid >= 0) return sid;
    for (uint32_t i = 0; i < env.num_syms; ++i) {
        const auto& sym = env.syms[i];
        if (sym.asm_name_len == len && dev_streq(tu_str_ptr(env, src, sym.asm_name_off), len, name, len))
            return int32_t(i);
    }
    return -1;
}
