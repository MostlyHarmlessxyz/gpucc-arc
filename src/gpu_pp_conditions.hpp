#pragma once
#include "gpu_pp_expand.cuh"

namespace gpu::pp {

// A short chain of identifiers or defined(...) terms with one connective.
// Only syntax is shared across TUs. Values depend on the current macro epoch.
constexpr uint32_t max_terms = 4;
enum TermFlags : uint8_t { negate = 1, last_term = 2, disjunction = 4 };

inline bool compile_condition(const VfsDirEntry& dir, const char* text, IfBcInst* code) {
    uint32_t pos = dir.arg_off;
    const uint32_t end = pos + dir.arg_len;
    auto spaces = [&] {
        while (pos < end && is_space_ch((unsigned char)text[pos])) ++pos;
    };
    auto take = [&](char c) {
        spaces();
        if (pos == end || text[pos] != c) return false;
        ++pos;
        return true;
    };
    auto identifier = [&](IfBcInst& term) {
        spaces();
        if (pos == end || !is_ident_start_ch((unsigned char)text[pos])) return false;
        term.aux = pos;
        term.val = 14695981039346656037ULL;
        do {
            term.val ^= (unsigned char)text[pos++];
            term.val *= 1099511628211ULL;
        } while (pos < end && is_ident_cont_ch((unsigned char)text[pos]));
        if (pos - term.aux > UINT16_MAX) return false;
        term.len = uint16_t(pos - term.aux);
        return true;
    };

    char join = 0;
    for (unsigned i = 0; i < max_terms; ++i) {
        IfBcInst term{};
        if (take('!')) term.flags = negate;
        if (!identifier(term)) return false;
        if (dev_streq_cstr(text + term.aux, term.len, "defined")) {
            bool parens = take('(');
            if (!identifier(term) || (parens && !take(')'))) return false;
            term.op = IBC_PUSH_DEFINED;
        } else {
            // Leave dynamic builtins to the full interpreter.
            if (term.len >= 2 && text[term.aux] == '_' && text[term.aux + 1] == '_') return false;
            term.op = IBC_PUSH_IDENT;
        }
        spaces();
        if (pos == end) {
            term.flags |= last_term;
            code[i] = term;
            return true;
        }
        const char c = text[pos++];
        if ((c != '|' && c != '&') || pos == end || text[pos++] != c || (join && join != c))
            return false;
        join = c;
        if (join == '|') term.flags |= disjunction;
        code[i] = term;
    }
    return false;
}

inline bool test_condition(const VfsDirEntry& dir, const PpTuState& state,
                           const PpVfsShared& shared, const char* data, bool& result) {
    if (!shared.if_bc || dir.macro_def_id == UINT32_MAX) return false;
    for (unsigned i = 0; i < max_terms; ++i) {
        const auto term = shared.if_bc[dir.macro_def_id + i];
        const auto* name = data + term.aux;
        const int32_t id = pp_if_lookup_active(&state, &shared, name, term.len, term.val);
        bool value = id >= 0;
        if (term.op == IBC_PUSH_DEFINED) {
            if (!value && term.len == 8)
                value = dev_streq_cstr(name, 8, "__LINE__") || dev_streq_cstr(name, 8, "__FILE__");
        } else if (id >= 0) {
            const auto& macro = shared.defs[state.macros[id].def_id];
            if (macro.num_params >= 0 || !(macro.flags & VMD_SIMPLE_INT)) return false;
            value = macro.simple_int_val != 0;
        }
        if (term.flags & negate) value = !value;
        if ((term.flags & last_term) || value == bool(term.flags & disjunction)) {
            result = value;
            return true;
        }
    }
    return false;
}

} // namespace gpu::pp
