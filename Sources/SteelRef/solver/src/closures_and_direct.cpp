// SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0
//
// Loop-closure row assembly and sparse direct loop-closure solver, ported from
// Newton's `closure_direct_symbolic.py`, `closure_direct_sparse.py`, and
// `closure_direct_sweep.py` at commit a43b52fbfac1bfc9d7ab3af41cf7425d0f03540e.
// See Documentation/THIRD_PARTY_NOTICES.md.

#include "steel_ref/constraints/closure_direct.hpp"
#include "steel_ref/constraints/closures.hpp"
#include "steel_ref/constraints/row_assembly.hpp"
#include "steel_ref/dynamics/rod_material.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace steel_ref {

namespace {

/// 3x3 cyclic Jacobi eigenvectors as rows of E (descending eigenvalue, largest-magnitude component >= 0),
/// matching `SteelSolve.swift`'s `sym3Eig` in float32.
inline void closure_sym3_eig(
    float g0, float g1, float g2, float g3, float g4, float g5,
    float E[3][3]
) noexcept {
    float a[3][3] = {
        {g0, g3, g4},
        {g3, g1, g5},
        {g4, g5, g2},
    };
    float V[3][3] = {
        {1.0f, 0.0f, 0.0f},
        {0.0f, 1.0f, 0.0f},
        {0.0f, 0.0f, 1.0f},
    };
    for (int sweep = 0; sweep < 6; ++sweep) {
        for (int pr = 0; pr < 3; ++pr) {
            const int p = (pr == 2) ? 1 : 0;
            const int q = (pr == 0) ? 1 : 2;
            const float apq = a[p][q];
            if (apq == 0.0f || std::fabs(apq) <= 1.0e-30f * (std::fabs(a[p][p]) + std::fabs(a[q][q]))) {
                continue;
            }
            const float th = (a[q][q] - a[p][p]) / (2.0f * apq);
            const float t = (std::fabs(th) > 1.0e15f)
                ? (0.5f / th)
                : ((th < 0.0f ? -1.0f : 1.0f) / (std::fabs(th) + std::sqrt(th * th + 1.0f)));
            const float c = 1.0f / std::sqrt(t * t + 1.0f);
            const float s = t * c;
            for (int k = 0; k < 3; ++k) {
                const float x = a[k][p], y = a[k][q];
                a[k][p] = c * x - s * y;
                a[k][q] = s * x + c * y;
            }
            for (int k = 0; k < 3; ++k) {
                const float x = a[p][k], y = a[q][k];
                a[p][k] = c * x - s * y;
                a[q][k] = s * x + c * y;
            }
            for (int k = 0; k < 3; ++k) {
                const float x = V[k][p], y = V[k][q];
                V[k][p] = c * x - s * y;
                V[k][q] = s * x + c * y;
            }
        }
    }
    int o[3] = {0, 1, 2};
    if (a[o[1]][o[1]] > a[o[0]][o[0]]) std::swap(o[0], o[1]);
    if (a[o[2]][o[2]] > a[o[1]][o[1]]) std::swap(o[1], o[2]);
    if (a[o[1]][o[1]] > a[o[0]][o[0]]) std::swap(o[0], o[1]);
    for (int r = 0; r < 3; ++r) {
        const float x0 = V[0][o[r]];
        const float x1 = V[1][o[r]];
        const float x2 = V[2][o[r]];
        float best = x0;
        if (std::fabs(x1) > std::fabs(best)) best = x1;
        if (std::fabs(x2) > std::fabs(best)) best = x2;
        const float sg = best < 0.0f ? -1.0f : 1.0f;
        E[r][0] = sg * x0;
        E[r][1] = sg * x1;
        E[r][2] = sg * x2;
    }
}

inline float closure_live(float weight, float val) noexcept {
    return weight != 0.0f ? val : 0.0f;
}

inline bool closure_is_factored(const Workspace& ws, int32_t c) noexcept {
    return ws.closure_direct_plan != nullptr &&
           c >= 0 &&
           static_cast<size_t>(c) < ws.closure_direct_plan->is_factored_closure.size() &&
           ws.closure_direct_plan->is_factored_closure[static_cast<size_t>(c)] != 0;
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// ClosureDirectPlan — Symbolic Analysis & Supernodal Cholesky
// ════════════════════════════════════════════════════════════════════════════

ClosureDirectPlan ClosureDirectPlan::build(
    const std::vector<int32_t>& parent,
    const std::vector<std::vector<int32_t>>& supports_in,
    const std::vector<int32_t>* order
) {
    ClosureDirectPlan p;
    const int32_t n = static_cast<int32_t>(parent.size());
    p.n = n;

    std::vector<std::vector<int32_t>> chains(static_cast<size_t>(n));
    int32_t max_len = 1;
    for (int32_t d = 0; d < n; ++d) {
        auto& c = chains[static_cast<size_t>(d)];
        int32_t k = d;
        while (k >= 0) {
            c.push_back(k);
            k = parent[static_cast<size_t>(k)];
        }
        if (static_cast<int32_t>(c.size()) > max_len) {
            max_len = static_cast<int32_t>(c.size());
        }
    }
    p.na_max = max_len;
    p.ancestors.assign(static_cast<size_t>(std::max(n * max_len, 1)), -1);
    p.na.assign(static_cast<size_t>(n), 0);
    for (int32_t d = 0; d < n; ++d) {
        const auto& c = chains[static_cast<size_t>(d)];
        p.na[static_cast<size_t>(d)] = static_cast<int32_t>(c.size());
        for (size_t s = 0; s < c.size(); ++s) {
            p.ancestors[static_cast<size_t>(d * max_len) + s] = c[s];
        }
    }
    p.supports = supports_in;
    int32_t max_sup = 1;
    for (const auto& sup : p.supports) {
        max_sup = std::max(max_sup, static_cast<int32_t>(sup.size()));
    }
    p.max_support = max_sup;

    // Pattern of K in original DOF order.
    std::vector<std::unordered_set<int32_t>> adj(static_cast<size_t>(n));
    for (int32_t d = 0; d < n; ++d) {
        const int32_t count = p.na[static_cast<size_t>(d)];
        for (int32_t s = 1; s < count; ++s) {
            const int32_t a = p.ancestors[static_cast<size_t>(d * max_len + s)];
            adj[static_cast<size_t>(d)].insert(a);
            adj[static_cast<size_t>(a)].insert(d);
        }
    }
    for (const auto& sup : p.supports) {
        for (int32_t a : sup) {
            for (int32_t b : sup) {
                if (b != a) adj[static_cast<size_t>(a)].insert(b);
            }
        }
    }

    // Elimination ordering.
    std::vector<int32_t> perm_int;
    if (order != nullptr) {
        perm_int = *order;
    } else {
        // Deterministic minimum-degree ordering (ties broken by lowest index).
        auto g = adj;
        std::vector<uint8_t> alive(static_cast<size_t>(n), 1);
        perm_int.reserve(static_cast<size_t>(n));
        for (int32_t step = 0; step < n; ++step) {
            int32_t best = -1;
            size_t best_deg = std::numeric_limits<size_t>::max();
            for (int32_t i = 0; i < n; ++i) {
                if (alive[static_cast<size_t>(i)] == 0) continue;
                const size_t deg = g[static_cast<size_t>(i)].size();
                if (deg < best_deg) {
                    best_deg = deg;
                    best = i;
                }
            }
            perm_int.push_back(best);
            const auto nb = g[static_cast<size_t>(best)];
            for (int32_t a : nb) {
                auto& ga = g[static_cast<size_t>(a)];
                for (int32_t b : nb) {
                    if (b != a) ga.insert(b);
                }
                ga.erase(best);
            }
            alive[static_cast<size_t>(best)] = 0;
        }
    }

    std::vector<int32_t> iperm_int(static_cast<size_t>(n), 0);
    for (int32_t new_idx = 0; new_idx < n; ++new_idx) {
        iperm_int[static_cast<size_t>(perm_int[static_cast<size_t>(new_idx)])] = new_idx;
    }
    p.perm = perm_int;
    p.iperm = iperm_int;

    // Symbolic elimination in permuted order.
    std::vector<std::unordered_set<int32_t>> g(static_cast<size_t>(n));
    for (int32_t d = 0; d < n; ++d) {
        const int32_t nd = iperm_int[static_cast<size_t>(d)];
        auto& s = g[static_cast<size_t>(nd)];
        for (int32_t a : adj[static_cast<size_t>(d)]) {
            s.insert(iperm_int[static_cast<size_t>(a)]);
        }
    }
    std::vector<std::vector<int32_t>> cols(static_cast<size_t>(n));
    for (int32_t k = 0; k < n; ++k) {
        std::vector<int32_t> nb;
        for (int32_t x : g[static_cast<size_t>(k)]) {
            if (x > k) nb.push_back(x);
        }
        std::sort(nb.begin(), nb.end());
        cols[static_cast<size_t>(k)] = nb;
        for (int32_t a : nb) {
            auto& ga = g[static_cast<size_t>(a)];
            for (int32_t b : nb) {
                if (b != a) ga.insert(b);
            }
        }
    }
    std::vector<int32_t> etree(static_cast<size_t>(n), -1);
    std::vector<int32_t> nchild(static_cast<size_t>(n), 0);
    for (int32_t k = 0; k < n; ++k) {
        if (!cols[static_cast<size_t>(k)].empty()) {
            const int32_t first = cols[static_cast<size_t>(k)][0];
            etree[static_cast<size_t>(k)] = first;
            nchild[static_cast<size_t>(first)] += 1;
        }
    }

    // Fundamental supernodes.
    std::vector<int32_t> sn_c0;
    if (n > 0) {
        sn_c0.push_back(0);
        for (int32_t j = 1; j < n; ++j) {
            const int32_t prev = j - 1;
            if (!(etree[static_cast<size_t>(prev)] == j &&
                  cols[static_cast<size_t>(prev)].size() == cols[static_cast<size_t>(j)].size() + 1 &&
                  nchild[static_cast<size_t>(j)] == 1)) {
                sn_c0.push_back(j);
            }
        }
        sn_c0.push_back(n);
    }
    const int32_t S = sn_c0.size() > 1 ? static_cast<int32_t>(sn_c0.size() - 1) : 0;
    std::vector<int32_t> sn_of(static_cast<size_t>(n), 0);
    std::vector<std::vector<int32_t>> R(static_cast<size_t>(S));
    std::vector<int32_t> sn_w(static_cast<size_t>(S), 0);
    std::vector<int32_t> sn_q(static_cast<size_t>(S), 0);
    std::vector<int32_t> sparent(static_cast<size_t>(S), -1);
    for (int32_t s = 0; s < S; ++s) {
        const int32_t c0 = sn_c0[static_cast<size_t>(s)];
        const int32_t c1 = sn_c0[static_cast<size_t>(s + 1)];
        for (int32_t j = c0; j < c1; ++j) sn_of[static_cast<size_t>(j)] = s;
        auto& rs = R[static_cast<size_t>(s)];
        rs.reserve(static_cast<size_t>(c1 - c0) + cols[static_cast<size_t>(c1 - 1)].size());
        for (int32_t j = c0; j < c1; ++j) rs.push_back(j);
        for (int32_t row : cols[static_cast<size_t>(c1 - 1)]) rs.push_back(row);
        sn_w[static_cast<size_t>(s)] = c1 - c0;
        sn_q[static_cast<size_t>(s)] = static_cast<int32_t>(rs.size());
    }
    for (int32_t s = 0; s < S; ++s) {
        const int32_t c1 = sn_c0[static_cast<size_t>(s + 1)];
        const int32_t ep = etree[static_cast<size_t>(c1 - 1)];
        sparent[static_cast<size_t>(s)] = ep >= 0 ? sn_of[static_cast<size_t>(ep)] : -1;
    }

    // Height levels in supernodal elimination tree.
    std::vector<int32_t> height(static_cast<size_t>(S), 0);
    for (int32_t s = 0; s < S; ++s) {
        const int32_t sp = sparent[static_cast<size_t>(s)];
        if (sp >= 0) {
            height[static_cast<size_t>(sp)] = std::max(
                height[static_cast<size_t>(sp)], height[static_cast<size_t>(s)] + 1);
        }
    }
    int32_t nlev = 0;
    if (S > 0) {
        int32_t max_h = 0;
        for (int32_t h : height) max_h = std::max(max_h, h);
        nlev = max_h + 1;
    }
    std::vector<int32_t> lvl_sn(static_cast<size_t>(S));
    for (int32_t s = 0; s < S; ++s) lvl_sn[static_cast<size_t>(s)] = s;
    std::sort(lvl_sn.begin(), lvl_sn.end(), [&](int32_t a, int32_t b) {
        if (height[static_cast<size_t>(a)] != height[static_cast<size_t>(b)]) {
            return height[static_cast<size_t>(a)] < height[static_cast<size_t>(b)];
        }
        return a < b;
    });
    std::vector<int32_t> lvl_start(static_cast<size_t>(nlev + 1), 0);
    int32_t cursor = 0;
    for (int32_t lev = 0; lev < nlev; ++lev) {
        lvl_start[static_cast<size_t>(lev)] = cursor;
        while (cursor < S && height[static_cast<size_t>(lvl_sn[static_cast<size_t>(cursor)])] == lev) {
            ++cursor;
        }
    }
    lvl_start[static_cast<size_t>(nlev)] = S;

    // Packed column storage.
    std::vector<int32_t> col_off(static_cast<size_t>(n + 1), 0);
    std::vector<int32_t> row_idx;
    for (int32_t s = 0; s < S; ++s) {
        const int32_t c0 = sn_c0[static_cast<size_t>(s)];
        const int32_t c1 = sn_c0[static_cast<size_t>(s + 1)];
        const auto& rs = R[static_cast<size_t>(s)];
        for (int32_t j = c0; j < c1; ++j) {
            const size_t start_off = static_cast<size_t>(j - c0);
            const int32_t len = static_cast<int32_t>(rs.size() - start_off);
            col_off[static_cast<size_t>(j + 1)] = col_off[static_cast<size_t>(j)] + len;
            for (size_t t = start_off; t < rs.size(); ++t) {
                row_idx.push_back(rs[t]);
            }
        }
    }
    const int32_t nnz = col_off[static_cast<size_t>(n)];
    std::vector<std::unordered_map<int32_t, int32_t>> pos_in(static_cast<size_t>(S));
    for (int32_t s = 0; s < S; ++s) {
        auto& mp = pos_in[static_cast<size_t>(s)];
        const auto& rs = R[static_cast<size_t>(s)];
        mp.reserve(rs.size());
        for (size_t pos = 0; pos < rs.size(); ++pos) {
            mp[rs[pos]] = static_cast<int32_t>(pos);
        }
    }
    auto entry = [&](int32_t i, int32_t j) -> int32_t {
        const int32_t s = sn_of[static_cast<size_t>(j)];
        return col_off[static_cast<size_t>(j)] + pos_in[static_cast<size_t>(s)].at(i) -
               (j - sn_c0[static_cast<size_t>(s)]);
    };

    // Left-looking update pairs (target s <- descendant d).
    std::vector<std::vector<std::array<int32_t, 4>>> pairs_by_target(static_cast<size_t>(S));
    std::vector<int32_t> rel_int;
    for (int32_t d = 0; d < S; ++d) {
        const int32_t w = sn_w[static_cast<size_t>(d)];
        const int32_t q = sn_q[static_cast<size_t>(d)];
        const auto& rd = R[static_cast<size_t>(d)];
        int32_t pos = w;
        while (pos < q) {
            const int32_t s = sn_of[static_cast<size_t>(rd[static_cast<size_t>(pos)])];
            int32_t p1 = pos;
            while (p1 < q && sn_of[static_cast<size_t>(rd[static_cast<size_t>(p1)])] == s) {
                ++p1;
            }
            const int32_t base = static_cast<int32_t>(rel_int.size());
            const auto& ps = pos_in[static_cast<size_t>(s)];
            for (int32_t t = pos; t < q; ++t) {
                rel_int.push_back(ps.at(rd[static_cast<size_t>(t)]));
            }
            pairs_by_target[static_cast<size_t>(s)].push_back({d, pos, p1, base});
            pos = p1;
        }
    }
    std::vector<int32_t> upd_start(static_cast<size_t>(S + 1), 0);
    std::vector<std::array<int32_t, 4>> flat_pairs;
    for (int32_t s = 0; s < S; ++s) {
        const auto& v = pairs_by_target[static_cast<size_t>(s)];
        flat_pairs.insert(flat_pairs.end(), v.begin(), v.end());
        upd_start[static_cast<size_t>(s + 1)] = static_cast<int32_t>(flat_pairs.size());
    }

    // Row-wise off-diagonal structure of L for forward solve.
    std::vector<std::vector<std::pair<int32_t, int32_t>>> rows_of(static_cast<size_t>(n));
    for (int32_t j = 0; j < n; ++j) {
        for (int32_t t = col_off[static_cast<size_t>(j)] + 1;
             t < col_off[static_cast<size_t>(j + 1)]; ++t) {
            rows_of[static_cast<size_t>(row_idx[static_cast<size_t>(t)])].push_back({j, t});
        }
    }
    std::vector<int32_t> row_ptr(static_cast<size_t>(n + 1), 0);
    std::vector<int32_t> row_col;
    std::vector<int32_t> row_ent;
    for (int32_t i = 0; i < n; ++i) {
        for (const auto& [j, t] : rows_of[static_cast<size_t>(i)]) {
            row_col.push_back(j);
            row_ent.push_back(t);
        }
        row_ptr[static_cast<size_t>(i + 1)] = static_cast<int32_t>(row_col.size());
    }

    // Assembly gather tables.
    std::vector<int32_t> h_idx(static_cast<size_t>(nnz), -1);
    for (int32_t d = 0; d < n; ++d) {
        for (int32_t s = 0; s < p.na[static_cast<size_t>(d)]; ++s) {
            const int32_t a = p.ancestors[static_cast<size_t>(d * max_len + s)];
            const int32_t i = iperm_int[static_cast<size_t>(d)];
            const int32_t j = iperm_int[static_cast<size_t>(a)];
            h_idx[static_cast<size_t>(entry(std::max(i, j), std::min(i, j)))] = d * max_len + s;
        }
    }
    std::vector<std::vector<std::array<int32_t, 3>>> contrib(static_cast<size_t>(nnz));
    for (size_t k = 0; k < p.supports.size(); ++k) {
        const auto& sup = p.supports[k];
        for (size_t a = 0; a < sup.size(); ++a) {
            for (size_t b = a; b < sup.size(); ++b) {
                const int32_t i = iperm_int[static_cast<size_t>(sup[a])];
                const int32_t j = iperm_int[static_cast<size_t>(sup[b])];
                contrib[static_cast<size_t>(entry(std::max(i, j), std::min(i, j)))].push_back(
                    {static_cast<int32_t>(k), static_cast<int32_t>(a), static_cast<int32_t>(b)});
            }
        }
    }
    std::vector<int32_t> asm_ptr(static_cast<size_t>(nnz + 1), 0);
    std::vector<std::array<int32_t, 3>> asm_rec;
    for (int32_t e = 0; e < nnz; ++e) {
        const auto& ce = contrib[static_cast<size_t>(e)];
        asm_rec.insert(asm_rec.end(), ce.begin(), ce.end());
        asm_ptr[static_cast<size_t>(e + 1)] = static_cast<int32_t>(asm_rec.size());
    }

    // g0 = -J^T W r0 gather per permuted DOF.
    std::vector<std::vector<std::array<int32_t, 2>>> g_lists(static_cast<size_t>(n));
    for (size_t k = 0; k < p.supports.size(); ++k) {
        const auto& sup = p.supports[k];
        for (size_t a = 0; a < sup.size(); ++a) {
            g_lists[static_cast<size_t>(iperm_int[static_cast<size_t>(sup[a])])].push_back(
                {static_cast<int32_t>(k), static_cast<int32_t>(a)});
        }
    }
    std::vector<int32_t> g_ptr(static_cast<size_t>(n + 1), 0);
    std::vector<std::array<int32_t, 2>> g_list;
    for (int32_t i = 0; i < n; ++i) {
        const auto& gl = g_lists[static_cast<size_t>(i)];
        g_list.insert(g_list.end(), gl.begin(), gl.end());
        g_ptr[static_cast<size_t>(i + 1)] = static_cast<int32_t>(g_list.size());
    }

    // Rows of H in permuted order for refinement products H * x.
    std::vector<std::vector<std::array<int32_t, 2>>> h_rows(static_cast<size_t>(n));
    for (int32_t d = 0; d < n; ++d) {
        for (int32_t s = 0; s < p.na[static_cast<size_t>(d)]; ++s) {
            const int32_t a = p.ancestors[static_cast<size_t>(d * max_len + s)];
            const int32_t ha_idx = d * max_len + s;
            h_rows[static_cast<size_t>(iperm_int[static_cast<size_t>(d)])].push_back(
                {ha_idx, iperm_int[static_cast<size_t>(a)]});
            if (s > 0) {
                h_rows[static_cast<size_t>(iperm_int[static_cast<size_t>(a)])].push_back(
                    {ha_idx, iperm_int[static_cast<size_t>(d)]});
            }
        }
    }
    std::vector<int32_t> h_ptr(static_cast<size_t>(n + 1), 0);
    std::vector<std::array<int32_t, 2>> h_list;
    for (int32_t i = 0; i < n; ++i) {
        const auto& hr = h_rows[static_cast<size_t>(i)];
        h_list.insert(h_list.end(), hr.begin(), hr.end());
        h_ptr[static_cast<size_t>(i + 1)] = static_cast<int32_t>(h_list.size());
    }

    p.supernode_count = S;
    p.level_count = nlev;
    p.sn_c0 = std::move(sn_c0);
    p.sn_w = std::move(sn_w);
    p.sn_q = std::move(sn_q);
    p.lvl_sn = std::move(lvl_sn);
    p.lvl_start = std::move(lvl_start);
    p.nnz = nnz;
    p.col_off = std::move(col_off);
    p.row_idx = std::move(row_idx);
    p.upd_start = std::move(upd_start);
    p.pairs = std::move(flat_pairs);
    p.rel = std::move(rel_int);
    p.row_ptr = std::move(row_ptr);
    p.row_col = std::move(row_col);
    p.row_ent = std::move(row_ent);
    p.h_idx = std::move(h_idx);
    p.asm_ptr = std::move(asm_ptr);
    p.asm_rec = std::move(asm_rec);
    p.g_ptr = std::move(g_ptr);
    p.g_list = std::move(g_list);
    p.h_ptr = std::move(h_ptr);
    p.h_list = std::move(h_list);
    return p;
}

std::vector<float> ClosureDirectPlan::extract_ancestor_h(const float* dense_h) const {
    std::vector<float> ha(static_cast<size_t>(n * na_max), 0.0f);
    for (int32_t d = 0; d < n; ++d) {
        const int32_t cnt = na[static_cast<size_t>(d)];
        for (int32_t s = 0; s < cnt; ++s) {
            const int32_t a = ancestors[static_cast<size_t>(d * na_max + s)];
            ha[static_cast<size_t>(d * na_max + s)] = dense_h[static_cast<size_t>(d * n + a)];
        }
    }
    return ha;
}

std::vector<float> ClosureDirectPlan::assemble(
    const std::vector<float>& ha,
    const std::vector<std::vector<float>>& scaled_j,
    const std::vector<int32_t>& row_counts
) const {
    std::vector<float> lv(static_cast<size_t>(nnz), 0.0f);
    for (int32_t e = 0; e < nnz; ++e) {
        const size_t eu = static_cast<size_t>(e);
        float v = (h_idx[eu] >= 0) ? ha[static_cast<size_t>(h_idx[eu])] : 0.0f;
        for (int32_t c = asm_ptr[eu]; c < asm_ptr[eu + 1u]; ++c) {
            const auto& rec = asm_rec[static_cast<size_t>(c)];
            const size_t k = static_cast<size_t>(rec[0]);
            const int32_t a = rec[1];
            const int32_t b = rec[2];
            const int32_t rc = row_counts[k];
            const int32_t ns = static_cast<int32_t>(supports[k].size());
            const auto& jk = scaled_j[k];
            for (int32_t r = 0; r < rc; ++r) {
                v += jk[static_cast<size_t>(r * ns + a)] * jk[static_cast<size_t>(r * ns + b)];
            }
        }
        lv[eu] = v;
    }
    return lv;
}

ClosureDirectPlan::FactorResult ClosureDirectPlan::factor(
    const std::vector<float>& assembled_k,
    float pivot_floor, float pivot_shift
) const {
    std::vector<float> diag_k(static_cast<size_t>(n), 0.0f);
    for (int32_t i = 0; i < n; ++i) {
        diag_k[static_cast<size_t>(i)] = assembled_k[static_cast<size_t>(col_off[static_cast<size_t>(i)])];
    }

    auto try_factor = [&](const std::vector<float>& initial, bool enforce_floor, bool& failed) -> std::vector<float> {
        std::vector<float> lv = initial;
        failed = false;
        for (int32_t lev = 0; lev < level_count; ++lev) {
            for (int32_t li = lvl_start[static_cast<size_t>(lev)];
                 li < lvl_start[static_cast<size_t>(lev + 1)]; ++li) {
                const int32_t s = lvl_sn[static_cast<size_t>(li)];
                const int32_t c0 = sn_c0[static_cast<size_t>(s)];
                const int32_t w = sn_w[static_cast<size_t>(s)];
                const int32_t q = sn_q[static_cast<size_t>(s)];
                for (int32_t ui = upd_start[static_cast<size_t>(s)];
                     ui < upd_start[static_cast<size_t>(s + 1)]; ++ui) {
                    const auto& pr = pairs[static_cast<size_t>(ui)];
                    const int32_t d = pr[0];
                    const int32_t p0 = pr[1];
                    const int32_t p1 = pr[2];
                    const int32_t base = pr[3];
                    const int32_t c0d = sn_c0[static_cast<size_t>(d)];
                    const int32_t wd = sn_w[static_cast<size_t>(d)];
                    const int32_t qd = sn_q[static_cast<size_t>(d)];
                    const int32_t c0d_off = col_off[static_cast<size_t>(c0d)];
                    for (int32_t pj = p0; pj < p1; ++pj) {
                        const int32_t t = row_idx[static_cast<size_t>(c0d_off + pj)] - c0;
                        const int32_t col_t = col_off[static_cast<size_t>(c0 + t)] - t;
                        for (int32_t pi = pj; pi < qd; ++pi) {
                            float acc = 0.0f;
                            for (int32_t c = 0; c < wd; ++c) {
                                const int32_t oc = col_off[static_cast<size_t>(c0d + c)] - c;
                                acc += lv[static_cast<size_t>(oc + pi)] * lv[static_cast<size_t>(oc + pj)];
                            }
                            const int32_t dst = col_t + rel[static_cast<size_t>(base + pi - p0)];
                            lv[static_cast<size_t>(dst)] -= acc;
                        }
                    }
                }
                for (int32_t t = 0; t < w; ++t) {
                    const int32_t o = col_off[static_cast<size_t>(c0 + t)];
                    const float raw = lv[static_cast<size_t>(o)];
                    const float floor_val = std::max(pivot_floor * diag_k[static_cast<size_t>(c0 + t)], 1.0e-30f);
                    if (enforce_floor && (!std::isfinite(raw) || raw <= floor_val)) {
                        failed = true;
                    }
                    const float piv = std::sqrt(std::max(raw, floor_val));
                    lv[static_cast<size_t>(o)] = piv;
                    const float inv_piv = 1.0f / piv;
                    for (int32_t u = 1; u < q - t; ++u) {
                        lv[static_cast<size_t>(o + u)] *= inv_piv;
                    }
                    for (int32_t t2 = t + 1; t2 < w; ++t2) {
                        const int32_t o2 = col_off[static_cast<size_t>(c0 + t2)];
                        const float scale = lv[static_cast<size_t>(o + t2 - t)];
                        for (int32_t u = 0; u < q - t2; ++u) {
                            lv[static_cast<size_t>(o2 + u)] -= lv[static_cast<size_t>(o + t2 - t + u)] * scale;
                        }
                    }
                }
            }
        }
        return lv;
    };

    bool failed = false;
    auto l0 = try_factor(assembled_k, true, failed);
    if (!failed) {
        return {std::move(l0), std::move(diag_k), false};
    }
    std::vector<float> shifted_k = assembled_k;
    for (int32_t i = 0; i < n; ++i) {
        shifted_k[static_cast<size_t>(col_off[static_cast<size_t>(i)])] +=
            pivot_shift * diag_k[static_cast<size_t>(i)];
    }
    bool unused_failed = false;
    auto l1 = try_factor(shifted_k, false, unused_failed);
    return {std::move(l1), std::move(diag_k), true};
}

void ClosureDirectPlan::trisolve(const std::vector<float>& L, std::vector<float>& x) const {
    for (int32_t i = 0; i < n; ++i) {
        const size_t iu = static_cast<size_t>(i);
        float acc = 0.0f;
        for (int32_t e = row_ptr[iu]; e < row_ptr[iu + 1u]; ++e) {
            const size_t eu = static_cast<size_t>(e);
            acc += L[static_cast<size_t>(row_ent[eu])] * x[static_cast<size_t>(row_col[eu])];
        }
        x[iu] = (x[iu] - acc) / L[static_cast<size_t>(col_off[iu])];
    }
    for (int32_t j = n - 1; j >= 0; --j) {
        const size_t ju = static_cast<size_t>(j);
        const int32_t o = col_off[ju];
        const int32_t o1 = col_off[ju + 1u];
        float acc = 0.0f;
        for (int32_t e = o + 1; e < o1; ++e) {
            const size_t eu = static_cast<size_t>(e);
            acc += L[eu] * x[static_cast<size_t>(row_idx[eu])];
        }
        x[ju] = (x[ju] - acc) / L[static_cast<size_t>(o)];
    }
}

std::vector<float> ClosureDirectPlan::mul_h(
    const std::vector<float>& ha,
    const std::vector<float>& x,
    const std::vector<float>& diag_k,
    bool shifted, float pivot_shift
) const {
    std::vector<float> out(static_cast<size_t>(n), 0.0f);
    for (int32_t i = 0; i < n; ++i) {
        const size_t iu = static_cast<size_t>(i);
        float s = shifted ? (pivot_shift * diag_k[iu] * x[iu]) : 0.0f;
        for (int32_t c = h_ptr[iu]; c < h_ptr[iu + 1u]; ++c) {
            const auto& rec = h_list[static_cast<size_t>(c)];
            s += ha[static_cast<size_t>(rec[0])] * x[static_cast<size_t>(rec[1])];
        }
        out[iu] = s;
    }
    return out;
}

std::shared_ptr<ClosureDirectModelPlan> build_closure_direct_model_plan(const ModelData& m) {
    const size_t nc = m.closure_body_a.size();
    if (nc == 0) return nullptr;

    std::vector<uint8_t> prescribed_art(static_cast<size_t>(m.articulation_count), 0);
    for (int32_t art = 0; art < m.articulation_count; ++art) {
        const int32_t j0 = m.art_joint_start[static_cast<size_t>(art)];
        const int32_t j1 = m.art_joint_start[static_cast<size_t>(art + 1)];
        for (int32_t j = j0; j < j1; ++j) {
            if (m.joint_is_prescribed(j)) {
                prescribed_art[static_cast<size_t>(art)] = 1;
                break;
            }
        }
    }

    std::vector<std::vector<int32_t>> closures_by_art(static_cast<size_t>(m.articulation_count));
    std::vector<uint8_t> is_factored(nc, 0);
    for (size_t c = 0; c < nc; ++c) {
        const int32_t body_a = m.closure_body_a[c];
        const int32_t body_b = m.closure_body_b[c];
        if (body_b < 0) continue;
        if (c < m.closure_starts_released.size() && m.closure_starts_released[c] != 0) continue;
        const int32_t art_b = m.art_of_body(body_b);
        if (art_b < 0 || prescribed_art[static_cast<size_t>(art_b)] != 0) continue;
        const int32_t art_a = (body_a >= 0) ? m.art_of_body(body_a) : -1;
        if (body_a >= 0 && (art_a < 0 || prescribed_art[static_cast<size_t>(art_a)] != 0)) {
            continue;
        }
        const bool same_or_world = (body_a < 0) || (art_a == art_b);
        const bool has_rotor =
            (c < m.closure_armature.size() && m.closure_armature[c] > 0.0f) ||
            (c < m.closure_damping.size() && m.closure_damping[c] > 0.0f);
        const bool is_cable = c < m.closure_is_cable.size() && m.closure_is_cable[c] != 0;
        if (!same_or_world || has_rotor || is_cable) continue;
        closures_by_art[static_cast<size_t>(art_b)].push_back(static_cast<int32_t>(c));
        is_factored[c] = 1;
    }

    auto model_plan = std::make_shared<ClosureDirectModelPlan>();
    model_plan->instance_of_art.assign(static_cast<size_t>(m.articulation_count), -1);
    model_plan->is_factored_closure = std::move(is_factored);

    using PlanKey = std::pair<std::vector<int32_t>, std::vector<std::vector<int32_t>>>;
    std::map<PlanKey, int32_t> plan_cache;

    for (int32_t art = 0; art < m.articulation_count; ++art) {
        const auto& cls = closures_by_art[static_cast<size_t>(art)];
        if (cls.empty()) continue;
        const int32_t dof_start = m.art_dof_start[static_cast<size_t>(art)];
        const int32_t dof_count = m.art_dof_count[static_cast<size_t>(art)];
        if (dof_count <= 0) continue;
        const int32_t j_start = m.art_joint_start[static_cast<size_t>(art)];
        const int32_t j_end = m.art_joint_start[static_cast<size_t>(art + 1)];

        std::vector<int32_t> parent_dof(static_cast<size_t>(dof_count), -1);
        for (int32_t j = j_start; j < j_end; ++j) {
            const int32_t ds = m.joint_qd_start[static_cast<size_t>(j)] - dof_start;
            const int32_t de = m.joint_qd_start[static_cast<size_t>(j + 1)] - dof_start;
            int32_t p_dof = -1;
            int32_t curr = m.joint_ancestor[static_cast<size_t>(j)];
            while (curr >= j_start) {
                const int32_t p_end = m.joint_qd_start[static_cast<size_t>(curr + 1)] - dof_start;
                const int32_t p_start = m.joint_qd_start[static_cast<size_t>(curr)] - dof_start;
                if (p_end > p_start) {
                    p_dof = p_end - 1;
                    break;
                }
                curr = m.joint_ancestor[static_cast<size_t>(curr)];
            }
            for (int32_t d = ds; d < de; ++d) {
                parent_dof[static_cast<size_t>(d)] = (d == ds) ? p_dof : (d - 1);
            }
        }

        std::vector<std::vector<int32_t>> supports;
        supports.reserve(cls.size());
        for (int32_t c : cls) {
            std::set<int32_t> sup_set;
            const int32_t bodies[2] = {
                m.closure_body_a[static_cast<size_t>(c)],
                m.closure_body_b[static_cast<size_t>(c)],
            };
            for (int32_t body : bodies) {
                if (body < 0) continue;
                int32_t jj = m.joint_of_body(body);
                while (jj >= j_start) {
                    const int32_t ds = m.joint_qd_start[static_cast<size_t>(jj)] - dof_start;
                    const int32_t de = m.joint_qd_start[static_cast<size_t>(jj + 1)] - dof_start;
                    for (int32_t d = ds; d < de; ++d) sup_set.insert(d);
                    jj = m.joint_ancestor[static_cast<size_t>(jj)];
                }
            }
            supports.emplace_back(sup_set.begin(), sup_set.end());
        }

        PlanKey key{parent_dof, supports};
        int32_t plan_idx = 0;
        auto it = plan_cache.find(key);
        if (it != plan_cache.end()) {
            plan_idx = it->second;
        } else {
            plan_idx = static_cast<int32_t>(model_plan->plans.size());
            model_plan->plans.push_back(ClosureDirectPlan::build(parent_dof, supports));
            plan_cache.emplace(std::move(key), plan_idx);
        }

        model_plan->instance_of_art[static_cast<size_t>(art)] =
            static_cast<int32_t>(model_plan->instances.size());
        ClosureDirectModelPlan::LoopedArticulation inst;
        inst.articulation = art;
        inst.world = m.art_world[static_cast<size_t>(art)];
        inst.dof_start = dof_start;
        inst.dof_count = dof_count;
        inst.plan_index = plan_idx;
        inst.closure_indices = cls;
        model_plan->instances.push_back(std::move(inst));
    }

    if (model_plan->instances.empty()) return nullptr;
    return model_plan;
}

std::vector<DirectClosureStepState> solve_direct_closures(
    const ModelData& m, const Options& opt, Workspace& ws, RowStorage& rows,
    bool unbiased,
    const std::vector<DirectClosureStepState>* prev_states,
    const std::vector<uint8_t>* active_worlds
) {
    if (!ws.closure_direct_plan) return {};
    const auto& model_plan = *ws.closure_direct_plan;
    const float eps = opt.closure_direct_eps;
    const int32_t nsolve = std::max(1, 1 + opt.closure_direct_refinements);
    const int32_t response_refinements = opt.closure_direct_response_refinements;
    const float pivot_shift = opt.closure_direct_pivot_shift;
    const float pivot_floor = opt.effective_closure_direct_pivot_floor();
    const float mass_load = std::max(opt.mass_matrix_relative_load, 0.0f);
    const int32_t closure_pair_base = ws.contact_pair_warm_capacity * WarmLayout::kRowsPerPair;
    const bool skip_sweep = (prev_states != nullptr);

    std::vector<DirectClosureStepState> states;
    states.reserve(model_plan.instances.size());

    std::vector<uint8_t> world_swept(static_cast<size_t>(m.world_count), 0);

    for (size_t inst_idx = 0; inst_idx < model_plan.instances.size(); ++inst_idx) {
        const auto& inst = model_plan.instances[inst_idx];
        const int32_t w = inst.world;
        if (active_worlds != nullptr &&
            static_cast<size_t>(w) < active_worlds->size() &&
            (*active_worlds)[static_cast<size_t>(w)] == 0) {
            continue;
        }
        if (static_cast<size_t>(inst.articulation) < ws.art_active.size() &&
            ws.art_active[static_cast<size_t>(inst.articulation)] == 0) {
            continue;
        }

        const auto& plan = model_plan.plans[static_cast<size_t>(inst.plan_index)];
        WorldRows& r = rows.worlds[static_cast<size_t>(w)];
        const int32_t n = inst.dof_count;
        const int32_t dof_start = inst.dof_start;
        const float* rhs_arr = unbiased ? r.rhs_unbiased.data() : r.rhs.data();

        // Locate each factored closure's contiguous rows via row_identity.
        const size_t kl_count = inst.closure_indices.size();
        std::vector<int32_t> row_starts(kl_count, -1);
        std::vector<int32_t> row_counts(kl_count, 0);
        std::unordered_set<int32_t> closure_row_set;
        bool any_closure_row = false;
        for (size_t kl = 0; kl < kl_count; ++kl) {
            const int32_t c = inst.closure_indices[kl];
            const int32_t id_min = closure_pair_base + c * 6;
            const int32_t id_max = id_min + 6;
            int32_t first = -1;
            int32_t cnt = 0;
            for (int32_t row = 0; row < r.closure_end; ++row) {
                const int32_t id = r.row_identity[static_cast<size_t>(row)];
                if (id >= id_min && id < id_max) {
                    if (first < 0) first = row;
                    ++cnt;
                    closure_row_set.insert(row);
                    any_closure_row = true;
                }
            }
            row_starts[kl] = first;
            row_counts[kl] = cnt;
        }
        if (!any_closure_row) continue;

        // Build ancestor-layout Ha from H[art] (with mass_load folded on diagonal).
        const float* h_src = ws.H_ptr(inst.articulation);
        std::vector<float> dense_h(h_src, h_src + static_cast<size_t>(n * n));
        if (mass_load > 0.0f) {
            for (int32_t d = 0; d < n; ++d) {
                dense_h[static_cast<size_t>(d * n + d)] *= (1.0f + mass_load);
            }
        }
        const auto ha = plan.extract_ancestor_h(dense_h.data());

        // 1. Closure row weights W, sqrt(W), q = sqrt(W) * (J v_out + b), and scaled J.
        std::vector<std::vector<float>> scaled_j(kl_count);
        std::vector<std::vector<float>> sqrt_w(kl_count);
        std::vector<std::vector<float>> q_vals(kl_count);
        for (size_t kl = 0; kl < kl_count; ++kl) {
            const int32_t ns = static_cast<int32_t>(plan.supports[kl].size());
            const int32_t rc = row_counts[kl];
            const int32_t r_start = row_starts[kl];
            std::vector<float> jk(static_cast<size_t>(std::max(rc * ns, 1)), 0.0f);
            std::vector<float> swk(static_cast<size_t>(rc), 0.0f);
            std::vector<float> qk(static_cast<size_t>(rc), 0.0f);
            if (r_start >= 0 && rc > 0) {
                for (int32_t row_local = 0; row_local < rc; ++row_local) {
                    const int32_t row_idx = r_start + row_local;
                    r.lambda[static_cast<size_t>(row_idx)] = 0.0f;
                    const int32_t slot = (r.block_start[static_cast<size_t>(row_idx) * 2u] == dof_start) ? 0 : 1;
                    const float* j_ptr = r.j_slot(row_idx, slot);
                    float jv = 0.0f;
                    float js = 0.0f;
                    for (int32_t a = 0; a < ns; ++a) {
                        const int32_t d = plan.supports[kl][static_cast<size_t>(a)];
                        const float j_val = j_ptr[d];
                        jv += j_val * ws.v_out[static_cast<size_t>(dof_start + d)];
                        const float hd = ha[static_cast<size_t>(d * plan.na_max)];
                        if (hd > 0.0f) js += (j_val * j_val) / hd;
                    }
                    const float w_val = (js > 0.0f) ? (1.0f / (eps * js)) : 0.0f;
                    const float sw = std::sqrt(w_val);
                    const float b = rhs_arr[row_idx];
                    swk[static_cast<size_t>(row_local)] = sw;
                    qk[static_cast<size_t>(row_local)] = sw * (jv + b);
                    for (int32_t a = 0; a < ns; ++a) {
                        const int32_t d = plan.supports[kl][static_cast<size_t>(a)];
                        jk[static_cast<size_t>(row_local * ns + a)] = j_ptr[d] * sw;
                    }
                }
            }
            scaled_j[kl] = std::move(jk);
            sqrt_w[kl] = std::move(swk);
            q_vals[kl] = std::move(qk);
        }

        // 2. Assemble g0 = -J^T W r0 and P K P^T, then factor with automatic pivot-shift refactor.
        std::vector<float> g0(static_cast<size_t>(n), 0.0f);
        for (int32_t i = 0; i < n; ++i) {
            const size_t iu = static_cast<size_t>(i);
            float s = 0.0f;
            for (int32_t c = plan.g_ptr[iu]; c < plan.g_ptr[iu + 1u]; ++c) {
                const auto& rec = plan.g_list[static_cast<size_t>(c)];
                const size_t k = static_cast<size_t>(rec[0]);
                const int32_t a = rec[1];
                const int32_t rc = row_counts[k];
                const int32_t ns = static_cast<int32_t>(plan.supports[k].size());
                for (int32_t row_local = 0; row_local < rc; ++row_local) {
                    s += scaled_j[k][static_cast<size_t>(row_local * ns + a)] *
                         q_vals[k][static_cast<size_t>(row_local)];
                }
            }
            g0[iu] = -s;
        }
        const auto assembled_k = plan.assemble(ha, scaled_j, row_counts);
        const auto fac = plan.factor(assembled_k, pivot_floor, pivot_shift);

        // 3. Primal solve + refinements.
        std::vector<float> x = g0;
        std::vector<float> sm(static_cast<size_t>(n), 0.0f);
        for (int32_t it = 0; it < nsolve; ++it) {
            if (it > 0) {
                const auto hx = plan.mul_h(ha, x, fac.diag_k, fac.shifted, pivot_shift);
                for (int32_t i = 0; i < n; ++i) {
                    x[static_cast<size_t>(i)] = g0[static_cast<size_t>(i)] + hx[static_cast<size_t>(i)];
                }
            }
            plan.trisolve(fac.L, x);
            for (int32_t i = 0; i < n; ++i) {
                sm[static_cast<size_t>(i)] += x[static_cast<size_t>(i)];
            }
        }

        // 4. Update articulation velocity, record v_closure, compute initial closure impulses,
        //    and zero factored closure diagonals & lambdas so warm-realize and PGS skip them.
        std::vector<float> v_closure(static_cast<size_t>(n), 0.0f);
        for (int32_t i = 0; i < n; ++i) {
            const int32_t d = plan.perm[static_cast<size_t>(i)];
            ws.v_out[static_cast<size_t>(dof_start + d)] += x[static_cast<size_t>(i)];
            v_closure[static_cast<size_t>(d)] = ws.v_out[static_cast<size_t>(dof_start + d)];
        }
        std::vector<std::vector<float>> init_lambda(kl_count);
        for (size_t kl = 0; kl < kl_count; ++kl) {
            const int32_t r_start = row_starts[kl];
            const int32_t rc = row_counts[kl];
            std::vector<float> il(static_cast<size_t>(rc), 0.0f);
            if (r_start >= 0 && rc > 0) {
                const int32_t ns = static_cast<int32_t>(plan.supports[kl].size());
                const auto& jk = scaled_j[kl];
                for (int32_t row_local = 0; row_local < rc; ++row_local) {
                    const int32_t row_idx = r_start + row_local;
                    float dot_val = 0.0f;
                    for (int32_t a = 0; a < ns; ++a) {
                        const int32_t d = plan.supports[kl][static_cast<size_t>(a)];
                        dot_val += jk[static_cast<size_t>(row_local * ns + a)] *
                                   sm[static_cast<size_t>(plan.iperm[static_cast<size_t>(d)])];
                    }
                    il[static_cast<size_t>(row_local)] =
                        -sqrt_w[kl][static_cast<size_t>(row_local)] *
                        (static_cast<float>(nsolve) * q_vals[kl][static_cast<size_t>(row_local)] + dot_val);
                    r.lambda[static_cast<size_t>(row_idx)] = 0.0f;
                    r.diag[static_cast<size_t>(row_idx)] = 0.0f;
                }
            }
            init_lambda[kl] = std::move(il);
        }

        // 5. Sweep contact coupling: replace this articulation's block of Y with K^-1 J^T
        //    (plus optional refinements) and adjust diag for every non-closure row.
        std::unordered_map<int32_t, std::vector<float>> refined_z;
        if (skip_sweep) {
            if (inst_idx < prev_states->size() &&
                (*prev_states)[inst_idx].instance.articulation == inst.articulation) {
                refined_z = (*prev_states)[inst_idx].refined_z;
            } else {
                for (const auto& ps : *prev_states) {
                    if (ps.instance.articulation == inst.articulation) {
                        refined_z = ps.refined_z;
                        break;
                    }
                }
            }
        } else {
            world_swept[static_cast<size_t>(w)] = 1;
            for (int32_t row_idx = 0; row_idx < r.count; ++row_idx) {
                if (closure_row_set.find(row_idx) != closure_row_set.end()) continue;
                const size_t ru = static_cast<size_t>(row_idx);
                for (int32_t slot = 0; slot < 2; ++slot) {
                    if (r.block_start[ru * 2u + static_cast<size_t>(slot)] != dof_start ||
                        r.block_width[ru * 2u + static_cast<size_t>(slot)] != n) {
                        continue;
                    }
                    const float* j_ptr = r.j_slot(row_idx, slot);
                    float* y_ptr = r.y_slot(row_idx, slot);
                    std::vector<float> rhs_perm(static_cast<size_t>(n), 0.0f);
                    float old_dot = 0.0f;
                    bool any_nonzero = false;
                    for (int32_t d = 0; d < n; ++d) {
                        const float jv = j_ptr[d];
                        if (jv != 0.0f) {
                            any_nonzero = true;
                            rhs_perm[static_cast<size_t>(plan.iperm[static_cast<size_t>(d)])] = jv;
                            old_dot += jv * y_ptr[d];
                        }
                    }
                    if (!any_nonzero) continue;
                    plan.trisolve(fac.L, rhs_perm);
                    std::vector<float> z_sum_perm = rhs_perm;
                    if (response_refinements > 0) {
                        for (int32_t ref_it = 0; ref_it < response_refinements; ++ref_it) {
                            rhs_perm = plan.mul_h(ha, rhs_perm, fac.diag_k, fac.shifted, pivot_shift);
                            plan.trisolve(fac.L, rhs_perm);
                            for (int32_t i = 0; i < n; ++i) {
                                z_sum_perm[static_cast<size_t>(i)] += rhs_perm[static_cast<size_t>(i)];
                            }
                        }
                    }
                    float new_dot = 0.0f;
                    for (int32_t d = 0; d < n; ++d) {
                        const float y_new = rhs_perm[static_cast<size_t>(plan.iperm[static_cast<size_t>(d)])];
                        y_ptr[d] = y_new;
                        new_dot += j_ptr[d] * y_new;
                    }
                    r.diag[ru] = std::max(0.0f, r.diag[ru] + (new_dot - old_dot));
                    if (response_refinements > 0) {
                        std::vector<float> z_orig(static_cast<size_t>(n), 0.0f);
                        for (int32_t i = 0; i < n; ++i) {
                            z_orig[static_cast<size_t>(plan.perm[static_cast<size_t>(i)])] =
                                z_sum_perm[static_cast<size_t>(i)];
                        }
                        refined_z[row_idx] = std::move(z_orig);
                    }
                }
            }
        }

        DirectClosureStepState st;
        st.instance = inst;
        st.closure_row_start = std::move(row_starts);
        st.closure_row_count = std::move(row_counts);
        st.scaled_j = std::move(scaled_j);
        st.sqrt_w = std::move(sqrt_w);
        st.init_lambda = std::move(init_lambda);
        st.v_closure = std::move(v_closure);
        st.refined_z = std::move(refined_z);
        st.has_refined_z = (response_refinements > 0);
        states.push_back(std::move(st));
    }

    // Refresh coupled 3x3 contact Delassus blocks if any world's Y/diag changed.
    if (!skip_sweep && friction_coupled_mode(opt.friction_model) != 0) {
        for (int32_t w = 0; w < m.world_count; ++w) {
            if (world_swept[static_cast<size_t>(w)] == 0) continue;
            WorldRows& r = rows.worlds[static_cast<size_t>(w)];
            for (int32_t i = r.closure_end; i + 2 < r.contact_end; ++i) {
                const size_t iu = static_cast<size_t>(i);
                if (r.type[iu] == RowType::Contact &&
                    r.type[iu + 1u] == RowType::Friction && r.parent[iu + 1u] == i &&
                    r.type[iu + 2u] == RowType::Friction && r.parent[iu + 2u] == i) {
                    const float g_nn = std::max(r.diag[iu] - opt.cfm, 0.0f);
                    const float g_nt0 = row_coupling_jy(r, i, i + 1);
                    const float g_nt1 = row_coupling_jy(r, i, i + 2);
                    const float g_t0t0 = std::max(r.diag[iu + 1u] - opt.cfm, 0.0f);
                    const float g_t0t1 = row_coupling_jy(r, i + 2, i + 1);
                    const float g_t1t1 = std::max(r.diag[iu + 2u] - opt.cfm, 0.0f);
                    r.cone_g0[iu] = Vec3f(g_nn, g_nt0, g_nt1);
                    r.cone_g1[iu] = Vec3f(g_t0t0, g_t0t1, g_t1t1);
                }
            }
        }
    }

    return states;
}

void apply_direct_closure_reaction(
    const ModelData& /*m*/, const Workspace& ws, RowStorage& rows,
    const std::vector<DirectClosureStepState>& states
) {
    if (states.empty() || !ws.closure_direct_plan) return;
    const auto& model_plan = *ws.closure_direct_plan;

    for (const auto& st : states) {
        const auto& inst = st.instance;
        const auto& plan = model_plan.plans[static_cast<size_t>(inst.plan_index)];
        const int32_t w = inst.world;
        WorldRows& r = rows.worlds[static_cast<size_t>(w)];
        const int32_t n = inst.dof_count;
        const int32_t dof_start = inst.dof_start;

        std::vector<float> dv(static_cast<size_t>(n), 0.0f);
        if (st.has_refined_z) {
            for (const auto& [row_idx, z_row] : st.refined_z) {
                const float lam = r.lambda[static_cast<size_t>(row_idx)];
                if (lam != 0.0f) {
                    for (int32_t d = 0; d < n; ++d) {
                        dv[static_cast<size_t>(d)] += z_row[static_cast<size_t>(d)] * lam;
                    }
                }
            }
        } else {
            for (int32_t d = 0; d < n; ++d) {
                dv[static_cast<size_t>(d)] =
                    ws.v_out[static_cast<size_t>(dof_start + d)] - st.v_closure[static_cast<size_t>(d)];
            }
        }

        for (size_t kl = 0; kl < inst.closure_indices.size(); ++kl) {
            const int32_t r_start = st.closure_row_start[kl];
            const int32_t rc = st.closure_row_count[kl];
            if (r_start < 0 || rc <= 0) continue;
            const int32_t ns = static_cast<int32_t>(plan.supports[kl].size());
            const auto& jk = st.scaled_j[kl];
            for (int32_t row_local = 0; row_local < rc; ++row_local) {
                const int32_t row_idx = r_start + row_local;
                float dot_val = 0.0f;
                for (int32_t a = 0; a < ns; ++a) {
                    const int32_t d = plan.supports[kl][static_cast<size_t>(a)];
                    dot_val += jk[static_cast<size_t>(row_local * ns + a)] * dv[static_cast<size_t>(d)];
                }
                r.lambda[static_cast<size_t>(row_idx)] =
                    st.init_lambda[kl][static_cast<size_t>(row_local)] -
                    st.sqrt_w[kl][static_cast<size_t>(row_local)] * dot_val;
            }
        }
    }
}

// ════════════════════════════════════════════════════════════════════════════
// Loop Closures — Row Emission, Robustness, Schur Factorization, Sweep, Fracture
// ════════════════════════════════════════════════════════════════════════════

void finalize_closure_row_group(
    const Options& opt, Workspace& ws, WorldRows& r,
    int32_t c, int32_t start, int32_t count, bool is_rotor, bool is_cable
) {
    if (is_cable) return;

    constexpr float kPhiMax = 0.5f;
    const bool use_eigenbasis = opt.closure_eigenbasis || opt.closure_direct_solve;
    const int32_t active_count = is_rotor ? std::min(count, 3) : count;
    const bool is_hinge = (active_count == 5);

    const size_t c_base = static_cast<size_t>(c) * 6u;
    if (ws.closure_row_scale.size() < c_base + 6u) {
        ws.closure_row_scale.resize(c_base + 6u, 1.0f);
    }
    for (size_t axis = 0; axis < 6u; ++axis) {
        ws.closure_row_scale[c_base + axis] = 1.0f;
    }
    if (active_count <= 0) return;

    const size_t su = static_cast<size_t>(start);
    const int32_t w0 = r.block_width[su * 2u + 0u];
    const int32_t w1 = (r.block_start[su * 2u + 1u] >= 0) ? r.block_width[su * 2u + 1u] : 0;
    const int32_t widths[2] = {w0, w1};

    if (use_eigenbasis) {
        if (opt.closure_warmstart && ws.closure_basis.size() < c_base + 6u) {
            ws.closure_basis.resize(c_base + 6u, Vec3f::zero());
        }
        const int32_t group_count = (active_count == 6) ? 2 : 1;
        for (int32_t grp = 0; grp < group_count; ++grp) {
            const int32_t b0 = start + grp * 3;
            float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f;
            float g3 = 0.0f, g4 = 0.0f, g5 = 0.0f;
            for (int32_t slot = 0; slot < 2; ++slot) {
                const int32_t width = widths[slot];
                if (width <= 0) continue;
                const float* j0 = r.j_slot(b0, slot);
                const float* j1 = r.j_slot(b0 + 1, slot);
                const float* j2 = r.j_slot(b0 + 2, slot);
                for (int32_t d = 0; d < width; ++d) {
                    const float x0 = j0[d], x1 = j1[d], x2 = j2[d];
                    g0 += x0 * x0; g1 += x1 * x1; g2 += x2 * x2;
                    g3 += x0 * x1; g4 += x0 * x2; g5 += x1 * x2;
                }
            }
            float E[3][3];
            closure_sym3_eig(g0, g1, g2, g3, g4, g5, E);

            // Second 2x2 Jacobi pass on rows 1 & 2 to separate weak live vs null rows.
            float m11 = 0.0f, m22 = 0.0f, m12 = 0.0f;
            for (int32_t slot = 0; slot < 2; ++slot) {
                const int32_t width = widths[slot];
                if (width <= 0) continue;
                const float* j0 = r.j_slot(b0, slot);
                const float* j1 = r.j_slot(b0 + 1, slot);
                const float* j2 = r.j_slot(b0 + 2, slot);
                for (int32_t d = 0; d < width; ++d) {
                    const float x0 = j0[d], x1 = j1[d], x2 = j2[d];
                    const float y1 = E[1][0] * x0 + E[1][1] * x1 + E[1][2] * x2;
                    const float y2 = E[2][0] * x0 + E[2][1] * x1 + E[2][2] * x2;
                    m11 += y1 * y1;
                    m22 += y2 * y2;
                    m12 += y1 * y2;
                }
            }
            const float th2 = 0.5f * std::atan2(2.0f * m12, m11 - m22);
            const float c2 = std::cos(th2);
            const float s2 = std::sin(th2);
            for (int q = 0; q < 3; ++q) {
                const float u = E[1][q], v = E[2][q];
                E[1][q] = c2 * u + s2 * v;
                E[2][q] = -s2 * u + c2 * v;
            }
            if (opt.closure_warmstart) {
                for (int row = 0; row < 3; ++row) {
                    ws.closure_basis[c_base + static_cast<size_t>(grp * 3 + row)] =
                        Vec3f(E[row][0], E[row][1], E[row][2]);
                }
            }
            for (int32_t slot = 0; slot < 2; ++slot) {
                const int32_t width = widths[slot];
                if (width <= 0) continue;
                float* j0 = r.j_slot(b0, slot);
                float* j1 = r.j_slot(b0 + 1, slot);
                float* j2 = r.j_slot(b0 + 2, slot);
                for (int32_t d = 0; d < width; ++d) {
                    const float x0 = j0[d], x1 = j1[d], x2 = j2[d];
                    j0[d] = E[0][0] * x0 + E[0][1] * x1 + E[0][2] * x2;
                    j1[d] = E[1][0] * x0 + E[1][1] * x1 + E[1][2] * x2;
                    j2[d] = E[2][0] * x0 + E[2][1] * x1 + E[2][2] * x2;
                }
            }
            const size_t b0u = static_cast<size_t>(b0);
            const float p0 = r.phi[b0u], p1 = r.phi[b0u + 1u], p2 = r.phi[b0u + 2u];
            const float t0 = r.target_velocity[b0u];
            const float t1 = r.target_velocity[b0u + 1u];
            const float t2 = r.target_velocity[b0u + 2u];
            for (int i = 0; i < 3; ++i) {
                const float* wi = E[i];
                r.phi[b0u + static_cast<size_t>(i)] =
                    wi[0] * closure_live(wi[0], p0) +
                    wi[1] * closure_live(wi[1], p1) +
                    wi[2] * closure_live(wi[2], p2);
                r.target_velocity[b0u + static_cast<size_t>(i)] =
                    wi[0] * closure_live(wi[0], t0) +
                    wi[1] * closure_live(wi[1], t1) +
                    wi[2] * closure_live(wi[2], t2);
            }
        }

        // Rotate 2x2 hinge alignment group when is_hinge && active_count == 5.
        if (is_hinge) {
            const int32_t b3 = start + 3;
            const int32_t b4 = start + 4;
            float th = 0.0f;
            for (int pass = 0; pass < 2; ++pass) {
                const float c1 = std::cos(th), s1 = std::sin(th);
                float h00 = 0.0f, h11 = 0.0f, h01 = 0.0f;
                for (int32_t slot = 0; slot < 2; ++slot) {
                    const int32_t width = widths[slot];
                    if (width <= 0) continue;
                    const float* j3 = r.j_slot(b3, slot);
                    const float* j4 = r.j_slot(b4, slot);
                    for (int32_t d = 0; d < width; ++d) {
                        const float r3 = j3[d], r4 = j4[d];
                        const float x3 = c1 * r3 + s1 * r4;
                        const float x4 = -s1 * r3 + c1 * r4;
                        h00 += x3 * x3;
                        h11 += x4 * x4;
                        h01 += x3 * x4;
                    }
                }
                th += 0.5f * std::atan2(2.0f * h01, h00 - h11);
            }
            const float cs = std::cos(th), sn = std::sin(th);
            if (opt.closure_warmstart) {
                ws.closure_basis[c_base + 3u] = Vec3f(cs, sn, 0.0f);
                ws.closure_basis[c_base + 4u] = Vec3f(-sn, cs, 0.0f);
            }
            for (int32_t slot = 0; slot < 2; ++slot) {
                const int32_t width = widths[slot];
                if (width <= 0) continue;
                float* j3 = r.j_slot(b3, slot);
                float* j4 = r.j_slot(b4, slot);
                for (int32_t d = 0; d < width; ++d) {
                    const float r3 = j3[d], r4 = j4[d];
                    j3[d] = cs * r3 + sn * r4;
                    j4[d] = -sn * r3 + cs * r4;
                }
            }
            const size_t b3u = static_cast<size_t>(b3);
            const size_t b4u = static_cast<size_t>(b4);
            const float p3 = r.phi[b3u], p4 = r.phi[b4u];
            const float t3 = r.target_velocity[b3u], t4 = r.target_velocity[b4u];
            r.phi[b3u] = cs * closure_live(cs, p3) + sn * closure_live(sn, p4);
            r.phi[b4u] = -sn * closure_live(sn, p3) + cs * closure_live(cs, p4);
            r.target_velocity[b3u] = cs * closure_live(cs, t3) + sn * closure_live(sn, t4);
            r.target_velocity[b4u] = -sn * closure_live(sn, t3) + cs * closure_live(cs, t4);
        }

        // Unit-normalize each active closure row and clamp finite normalized phi to [-0.5, 0.5].
        constexpr float kAbsNormSqFloor = 1.0e-8f;
        constexpr float kRelNormSqTol = 1.0e-8f;
        float row_norm_sq[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int32_t row = 0; row < active_count; ++row) {
            const int32_t i = start + row;
            float norm_sq = 0.0f;
            for (int32_t slot = 0; slot < 2; ++slot) {
                const int32_t width = widths[slot];
                if (width <= 0) continue;
                const float* jp = r.j_slot(i, slot);
                for (int32_t d = 0; d < width; ++d) {
                    norm_sq += jp[d] * jp[d];
                }
            }
            row_norm_sq[row] = norm_sq;
        }
        for (int32_t row = 0; row < active_count; ++row) {
            const int32_t i = start + row;
            const size_t iu = static_cast<size_t>(i);
            const float norm_sq = row_norm_sq[row];
            float gmax = norm_sq;
            if (row < 3) {
                for (int32_t k = 0; k < std::min(3, active_count); ++k) {
                    gmax = std::max(gmax, row_norm_sq[k]);
                }
            } else if (active_count == 6) {
                for (int32_t k = 3; k < 6; ++k) gmax = std::max(gmax, row_norm_sq[k]);
            } else if (active_count == 5) {
                for (int32_t k = 3; k < 5; ++k) gmax = std::max(gmax, row_norm_sq[k]);
            }
            if (std::isfinite(norm_sq) && norm_sq > kAbsNormSqFloor && norm_sq > kRelNormSqTol * gmax) {
                const float inv = 1.0f / std::sqrt(norm_sq);
                for (int32_t slot = 0; slot < 2; ++slot) {
                    const int32_t width = widths[slot];
                    if (width <= 0) continue;
                    float* jp = r.j_slot(i, slot);
                    for (int32_t d = 0; d < width; ++d) jp[d] *= inv;
                }
                const float scaled_phi = r.phi[iu] * inv;
                r.phi[iu] = std::isfinite(scaled_phi)
                    ? std::min(std::max(scaled_phi, -kPhiMax), kPhiMax)
                    : scaled_phi;
                r.target_velocity[iu] *= inv;
                ws.closure_row_scale[c_base + static_cast<size_t>(row)] = inv;
            } else {
                for (int32_t slot = 0; slot < 2; ++slot) {
                    const int32_t width = widths[slot];
                    if (width <= 0) continue;
                    float* jp = r.j_slot(i, slot);
                    for (int32_t d = 0; d < width; ++d) jp[d] = 0.0f;
                }
                r.phi[iu] = 0.0f;
                r.target_velocity[iu] = 0.0f;
                ws.closure_row_scale[c_base + static_cast<size_t>(row)] = 0.0f;
            }
        }
    } else {
        // Legacy PGS scaling: bound finite normalized phi (|phi| <= 0.5 * |J|).
        for (int32_t i = start; i < start + active_count; ++i) {
            float norm_sq = 0.0f;
            for (int32_t slot = 0; slot < 2; ++slot) {
                const int32_t width = widths[slot];
                if (width <= 0) continue;
                const float* jp = r.j_slot(i, slot);
                for (int32_t d = 0; d < width; ++d) {
                    norm_sq += jp[d] * jp[d];
                }
            }
            const size_t iu = static_cast<size_t>(i);
            const float p = r.phi[iu];
            if (std::isfinite(norm_sq) && norm_sq > 1.0e-16f && std::isfinite(p)) {
                const float cap = kPhiMax * std::sqrt(norm_sq);
                r.phi[iu] = std::min(std::max(p, -cap), cap);
            }
        }
    }
}

void append_closure_rows(
    const ModelData& m, const Options& opt, float dt, const float* q,
    Workspace& ws, WorldRows& r, int32_t world, int32_t& demanded
) {
    (void)q;
    if (m.closure_body_a.empty()) return;
    if (static_cast<size_t>(world + 1) >= m.closure_world_start.size()) return;

    const size_t nc = m.closure_body_a.size();
    if (ws.closure_broken.size() < nc) ws.closure_broken.resize(nc, 0);
    if (ws.closure_row_scale.size() < nc * 6u) ws.closure_row_scale.resize(nc * 6u, 1.0f);
    if (opt.closure_warmstart && ws.closure_basis.size() < nc * 6u) {
        ws.closure_basis.resize(nc * 6u, Vec3f::zero());
    }

    const int32_t closure_pair_base = ws.contact_pair_warm_capacity * WarmLayout::kRowsPerPair;
    const int32_t cs = m.closure_world_start[static_cast<size_t>(world)];
    const int32_t ce = m.closure_world_start[static_cast<size_t>(world + 1)];

    auto alloc_row = [&](RowType t) noexcept -> int32_t {
        const int32_t idx = r.count;
        r.init_row(idx, t);
        const size_t base = static_cast<size_t>(idx) * static_cast<size_t>(r.stride);
        for (int32_t k = 0; k < r.stride; ++k) {
            r.J[base + static_cast<size_t>(k)] = 0.0f;
        }
        r.count = idx + 1;
        return idx;
    };

    for (int32_t c = cs; c < ce; ++c) {
        const size_t cu = static_cast<size_t>(c);
        if (ws.closure_broken[cu] != 0 || !m.closure_is_initially_enabled(c)) continue;
        const int32_t body_a = m.closure_body_a[cu];
        const int32_t body_b = m.closure_body_b[cu];
        if (body_b < 0) continue;
        if ((body_a >= 0 && ws.body_active[static_cast<size_t>(body_a)] == 0) ||
            (body_b >= 0 && ws.body_active[static_cast<size_t>(body_b)] == 0)) {
            continue;
        }
        // Sleeping skip: skip if all involved dynamic articulations are asleep.
        const bool a_asleep = (body_a < 0) || ws.body_is_asleep(m, body_a);
        const bool b_asleep = (body_b < 0) || ws.body_is_asleep(m, body_b);
        if (a_asleep && b_asleep) continue;

        if (opt.closure_warmstart) {
            for (int32_t a = 0; a < 6; ++a) {
                ws.closure_basis[cu * 6u + static_cast<size_t>(a)] = Vec3f::unit(a % 3);
            }
        }

        const bool is_cable = (cu < m.closure_is_cable.size()) && (m.closure_is_cable[cu] != 0);
        if (is_cable) {
            demanded += 6;
            if (r.count + 6 > r.max_rows) continue;
            const int32_t closure_start = r.count;
            const int32_t closure_end = closure_start + 6;
            const Vec3f p_a = (body_a >= 0)
                ? ws.body_q[static_cast<size_t>(body_a)].point(m.closure_r_a[cu])
                : m.closure_r_a[cu];
            const Vec3f p_b = ws.body_q[static_cast<size_t>(body_b)].point(m.closure_r_b[cu]);
            const Quatf q_a = (body_a >= 0) ? ws.body_q[static_cast<size_t>(body_a)].rot : Quatf::identity();
            const Quatf rp = (q_a * m.closure_cable_parent_rot[cu]).normalized();
            const Quatf rc = (ws.body_q[static_cast<size_t>(body_b)].rot * m.closure_cable_child_rot[cu]).normalized();
            const Quatf q_rel = (rp.conjugate() * rc).normalized();
            const Vec3f e_lin = rp.inverse().act(p_b - p_a);
            Vec3f e_ang;
            Mat3f Jw;
            rod_strain<float>(q_rel, m.closure_cable_rest_q[cu], e_ang, Jw);
            const bool same_art =
                (body_a >= 0) &&
                (m.art_of_body(body_a) == m.art_of_body(body_b));
            const bool has_dahl =
                !ws.dahl_closure_init.empty() &&
                cu < m.closure_cable_dahl_tau.size() &&
                m.closure_cable_dahl_tau[cu] > 0.0f &&
                m.closure_cable_dahl_eps_max[cu] > 0.0f;
            if (has_dahl && ws.dahl_closure_init[cu] == 0) {
                ws.dahl_closure_strain[cu] = e_ang;
                ws.dahl_closure_stress[cu] = Vec3f::zero();
                ws.dahl_closure_init[cu] = 1;
            }
            const Vec3f dahl_delta = has_dahl
                ? rod_angle_delta<float>(e_ang, ws.dahl_closure_strain[cu])
                : Vec3f::zero();
            const Vec3f omega_a = (body_a >= 0) ? ws.body_v[static_cast<size_t>(body_a)].ang : Vec3f::zero();
            const Vec3f omega_b = ws.body_v[static_cast<size_t>(body_b)].ang;
            const Vec3f rel_omega = omega_b - omega_a;
            const size_t base6 = cu * 6u;

            for (int32_t axis = 0; axis < 3; ++axis) {
                const float ke = m.closure_cable_ke[base6 + static_cast<size_t>(axis)];
                const float kd = m.closure_cable_kd[base6 + static_cast<size_t>(axis)];
                const float d_eff = kd + dt * ke;
                ws.closure_row_scale[base6 + static_cast<size_t>(axis)] = (d_eff > 0.0f) ? 1.0f : 0.0f;
                const Vec3f dir = rp.act(Vec3f::unit(axis));
                const int32_t i = alloc_row(RowType::Rotor);
                const size_t iu = static_cast<size_t>(i);
                if (d_eff > 0.0f) {
                    if (body_a >= 0) {
                        accumulate_point_block(m, ws, r, i, 0, body_a, p_b, dir, -1.0f);
                    }
                    const int32_t slot = (body_a >= 0 && !same_art) ? 1 : 0;
                    accumulate_point_block(m, ws, r, i, slot, body_b, p_b, dir, 1.0f);
                    r.mu[iu] = 1.0f / (dt * d_eff);
                    r.target_velocity[iu] = -(ke * e_lin[axis]) / d_eff;
                } else {
                    r.mu[iu] = 1.0f;
                    r.target_velocity[iu] = 0.0f;
                }
                r.parent[iu] = closure_end;
                r.phi[iu] = 0.0f;
                const int32_t id = closure_pair_base + c * 6 + axis;
                r.row_identity[iu] = id;
                const float warm_v = (id >= 0 && static_cast<size_t>(id) < ws.warm_lambda.size())
                    ? ws.warm_lambda[static_cast<size_t>(id)] : 0.0f;
                r.lambda[iu] = opt.closure_warmstart ? 0.0f : warm_v;
            }
            for (int32_t axis = 0; axis < 3; ++axis) {
                const float ke = m.closure_cable_ke[base6 + 3u + static_cast<size_t>(axis)];
                const float kd = m.closure_cable_kd[base6 + 3u + static_cast<size_t>(axis)];
                const Vec3f dir = rp.act(Jw.row(axis));
                const float rate = dot(dir, rel_omega);
                float sigma = 0.0f;
                float k_dahl = 0.0f;
                if (has_dahl) {
                    rod_dahl_terms<float>(
                        ws.dahl_closure_stress[cu][axis], dahl_delta[axis],
                        m.closure_cable_dahl_eps_max[cu], m.closure_cable_dahl_tau[cu],
                        ke, rate, sigma, k_dahl);
                }
                const float d_eff = kd + dt * (ke + k_dahl);
                ws.closure_row_scale[base6 + 3u + static_cast<size_t>(axis)] = (d_eff > 0.0f) ? 1.0f : 0.0f;
                const int32_t i = alloc_row(RowType::Rotor);
                const size_t iu = static_cast<size_t>(i);
                if (d_eff > 0.0f) {
                    if (body_a >= 0) {
                        accumulate_angular_block(m, ws, r, i, 0, body_a, dir, -1.0f);
                    }
                    const int32_t slot = (body_a >= 0 && !same_art) ? 1 : 0;
                    accumulate_angular_block(m, ws, r, i, slot, body_b, dir, 1.0f);
                    r.mu[iu] = 1.0f / (dt * d_eff);
                    r.target_velocity[iu] = -(ke * e_ang[axis] + sigma) / d_eff;
                } else {
                    r.mu[iu] = 1.0f;
                    r.target_velocity[iu] = 0.0f;
                }
                r.parent[iu] = closure_end;
                r.phi[iu] = 0.0f;
                const int32_t id = closure_pair_base + c * 6 + 3 + axis;
                r.row_identity[iu] = id;
                const float warm_v = (id >= 0 && static_cast<size_t>(id) < ws.warm_lambda.size())
                    ? ws.warm_lambda[static_cast<size_t>(id)] : 0.0f;
                r.lambda[iu] = opt.closure_warmstart ? 0.0f : warm_v;
            }
            finalize_closure_row_group(opt, ws, r, c, closure_start, 6, false, true);
            continue;
        }

        const bool locks_rot = (cu < m.closure_lock_rot.size()) && (m.closure_lock_rot[cu] != 0);
        const Vec3f local_hinge_axis =
            (cu < m.closure_hinge_axis_a.size()) ? m.closure_hinge_axis_a[cu] : Vec3f::zero();
        const bool is_hinge =
            (local_hinge_axis.x != 0.0f || local_hinge_axis.y != 0.0f || local_hinge_axis.z != 0.0f);
        const float armature = (cu < m.closure_armature.size()) ? m.closure_armature[cu] : 0.0f;
        const float damping = (cu < m.closure_damping.size()) ? m.closure_damping[cu] : 0.0f;
        const float impedance = armature + dt * damping;
        const int32_t closure_rows = is_hinge ? 5 : ((locks_rot || impedance > 0.0f) ? 6 : 3);
        demanded += closure_rows;
        if (r.count + closure_rows > r.max_rows) continue;

        const int32_t closure_start = r.count;
        const int32_t closure_end = closure_start + closure_rows;
        const int32_t art_b = m.art_of_body(body_b);
        const bool same_art =
            (body_a >= 0) && (m.art_of_body(body_a) == art_b);

        // Root-relative anchor gap (Newton PR #41).
        const Vec3f origin_b = ws.art_origin[static_cast<size_t>(art_b)];
        Vec3f p_a, p_b, gap;
        bool use_rel = false;
        if (body_a < 0) {
            p_a = m.closure_r_a[cu] - origin_b;
            p_b = (ws.body_q[static_cast<size_t>(body_b)].pos - origin_b) +
                  ws.body_q[static_cast<size_t>(body_b)].rot.act(m.closure_r_b[cu]);
            gap = p_a - p_b;
            use_rel = true;
        } else if (same_art) {
            p_a = (ws.body_q[static_cast<size_t>(body_a)].pos - origin_b) +
                  ws.body_q[static_cast<size_t>(body_a)].rot.act(m.closure_r_a[cu]);
            p_b = (ws.body_q[static_cast<size_t>(body_b)].pos - origin_b) +
                  ws.body_q[static_cast<size_t>(body_b)].rot.act(m.closure_r_b[cu]);
            gap = p_a - p_b;
            use_rel = true;
        } else {
            p_a = ws.body_q[static_cast<size_t>(body_a)].point(m.closure_r_a[cu]);
            p_b = ws.body_q[static_cast<size_t>(body_b)].point(m.closure_r_b[cu]);
            gap = p_a - p_b;
            use_rel = false;
        }

        const bool has_target_lin = cu < m.closure_target_linear.size();
        const bool has_target_ang = cu < m.closure_target_angular.size();

        for (int32_t axis = 0; axis < 3; ++axis) {
            const Vec3f dir = Vec3f::unit(axis);
            const int32_t i = alloc_row(RowType::Bilateral);
            const size_t iu = static_cast<size_t>(i);
            if (body_a >= 0) {
                if (use_rel) {
                    accumulate_point_block_relative(m, ws, r, i, 0, body_a, p_a, dir, 1.0f);
                } else {
                    accumulate_point_block(m, ws, r, i, 0, body_a, p_a, dir, 1.0f);
                }
            }
            const int32_t slot = (body_a >= 0 && !same_art) ? 1 : 0;
            if (use_rel) {
                accumulate_point_block_relative(m, ws, r, i, slot, body_b, p_b, dir, -1.0f);
            } else {
                accumulate_point_block(m, ws, r, i, slot, body_b, p_b, dir, -1.0f);
            }
            r.parent[iu] = closure_end;
            r.phi[iu] = gap[axis];
            if (has_target_lin) {
                r.target_velocity[iu] = -m.closure_target_linear[cu][axis];
            }
            const int32_t id = closure_pair_base + c * 6 + axis;
            r.row_identity[iu] = id;
            const float warm_v = (id >= 0 && static_cast<size_t>(id) < ws.warm_lambda.size())
                ? ws.warm_lambda[static_cast<size_t>(id)] : 0.0f;
            r.lambda[iu] = opt.closure_warmstart ? 0.0f : warm_v;
        }

        if (closure_rows > 3) {
            const Quatf q_a = (body_a >= 0) ? ws.body_q[static_cast<size_t>(body_a)].rot : Quatf::identity();
            const Quatf rest_rot = (cu < m.closure_rest_rot.size()) ? m.closure_rest_rot[cu] : Quatf::identity();
            const Quatf desired_b = (q_a * rest_rot).normalized();
            const Quatf q_error = (ws.body_q[static_cast<size_t>(body_b)].rot * desired_b.conjugate()).normalized();
            const Vec3f err = 2.0f * (q_error.w < 0.0f ? -q_error.imag() : q_error.imag());

            const Vec3f omega_a = (body_a >= 0) ? ws.body_v[static_cast<size_t>(body_a)].ang : Vec3f::zero();
            const Vec3f omega_b = ws.body_v[static_cast<size_t>(body_b)].ang;
            const Vec3f bias_a = (body_a >= 0) ? ws.body_a[static_cast<size_t>(body_a)].ang : Vec3f::zero();
            const Vec3f target =
                omega_b - omega_a + dt * (cross(omega_a, omega_b) - ws.body_a[static_cast<size_t>(body_b)].ang + bias_a);

            Vec3f angular_dirs[3] = {Vec3f::unit(0), Vec3f::unit(1), Vec3f::unit(2)};
            Vec3f angular_error = err;
            if (is_hinge) {
                const Vec3f helper = (std::fabs(local_hinge_axis.z) > 0.9f) ? Vec3f::unit(0) : Vec3f::unit(2);
                const Vec3f t1 = normalized(cross(local_hinge_axis, helper));
                angular_dirs[0] = q_a.act(t1);
                angular_dirs[1] = q_a.act(cross(local_hinge_axis, t1));
                const Vec3f axis_a = q_a.act(local_hinge_axis);
                const Vec3f local_b = (cu < m.closure_hinge_axis_b.size()) ? m.closure_hinge_axis_b[cu] : Vec3f::unit(2);
                const Vec3f axis_b = ws.body_q[static_cast<size_t>(body_b)].rot.act(local_b);
                const Vec3f misalignment = cross(axis_a, axis_b) * (dot(axis_a, axis_b) < 0.0f ? -1.0f : 1.0f);
                angular_error = Vec3f(
                    dot(angular_dirs[0], misalignment),
                    dot(angular_dirs[1], misalignment),
                    0.0f);
            }

            const int32_t ang_count = closure_rows - 3;
            for (int32_t axis = 0; axis < ang_count; ++axis) {
                const Vec3f& dir = angular_dirs[axis];
                const RowType rt = (impedance > 0.0f) ? RowType::Rotor : RowType::Bilateral;
                const int32_t i = alloc_row(rt);
                const size_t iu = static_cast<size_t>(i);
                if (body_a >= 0) {
                    accumulate_angular_block(m, ws, r, i, 0, body_a, dir, -1.0f);
                }
                const int32_t slot = (body_a < 0 || same_art) ? 0 : 1;
                accumulate_angular_block(m, ws, r, i, slot, body_b, dir, 1.0f);
                r.parent[iu] = closure_end;
                if (impedance > 0.0f) {
                    r.mu[iu] = 1.0f / impedance;
                    r.target_velocity[iu] = (armature / impedance) * target[axis];
                } else {
                    r.phi[iu] = angular_error[axis];
                    if (has_target_ang) {
                        r.target_velocity[iu] = dot(dir, m.closure_target_angular[cu]);
                    }
                }
                const int32_t id = closure_pair_base + c * 6 + 3 + axis;
                r.row_identity[iu] = id;
                const float warm_v = (id >= 0 && static_cast<size_t>(id) < ws.warm_lambda.size())
                    ? ws.warm_lambda[static_cast<size_t>(id)] : 0.0f;
                r.lambda[iu] = opt.closure_warmstart ? 0.0f : warm_v;
            }
        }

        finalize_closure_row_group(opt, ws, r, c, closure_start, closure_rows, impedance > 0.0f, false);
    }
}

void prepare_closure_factors(
    const ModelData& m, const Options& opt, float dt, Workspace& ws, RowStorage& rows,
    int32_t world, bool seed_warm
) {
    if (m.closure_body_a.empty()) return;
    if (ws.closure_factors.size() < m.closure_body_a.size() * 36u) {
        ws.closure_factors.resize(m.closure_body_a.size() * 36u, 0.0f);
    }
    const int32_t closure_pair_base = ws.contact_pair_warm_capacity * WarmLayout::kRowsPerPair;
    const int32_t w_start = (world < 0) ? 0 : world;
    const int32_t w_end = (world < 0) ? m.world_count : std::min(world + 1, m.world_count);

    for (int32_t w = w_start; w < w_end; ++w) {
        WorldRows& r = rows.worlds[static_cast<size_t>(w)];
        int32_t first = r.limit_end;
        while (first < r.closure_end) {
            const int32_t end = std::min(std::max(r.parent[static_cast<size_t>(first)], first + 1), r.closure_end);
            const int32_t n = end - first;
            const int32_t id = r.row_identity[static_cast<size_t>(first)];
            const int32_t c = (id - closure_pair_base) / 6;
            if (c < 0 || static_cast<size_t>(c) >= m.closure_body_a.size() || closure_is_factored(ws, c)) {
                first = end;
                continue;
            }
            float* matrix = ws.closure_factors.data() + static_cast<size_t>(c) * 36u;
            for (int32_t a = 0; a < n; ++a) {
                const int32_t row_a = first + a;
                for (int32_t b = 0; b <= a; ++b) {
                    const int32_t row_b = first + b;
                    float value = 0.0f;
                    if (a == b) {
                        value = r.diag[static_cast<size_t>(row_a)];
                    } else {
                        value = 0.5f * (row_coupling_jy(r, row_a, row_b) + row_coupling_jy(r, row_b, row_a));
                    }
                    matrix[a * n + b] = value;
                    matrix[b * n + a] = value;
                }
            }

            // Rank-aware in-place Cholesky.
            for (int32_t a = 0; a < n; ++a) {
                for (int32_t b = 0; b <= a; ++b) {
                    float sum = matrix[a * n + b];
                    for (int32_t k = 0; k < b; ++k) {
                        sum -= matrix[a * n + k] * matrix[b * n + k];
                    }
                    if (a == b) {
                        const float floor_val = std::max(opt.cfm, std::fabs(matrix[a * n + a]) * 1.0e-4f);
                        matrix[a * n + a] = (sum > floor_val) ? std::sqrt(sum) : -1.0f;
                    } else if (matrix[b * n + b] < 0.0f) {
                        matrix[a * n + b] = 0.0f;
                    } else {
                        matrix[a * n + b] = sum / matrix[b * n + b];
                    }
                }
            }

            if (seed_warm && opt.closure_warmstart &&
                ws.closure_basis.size() >= (static_cast<size_t>(c) + 1u) * 6u &&
                ws.closure_row_scale.size() >= (static_cast<size_t>(c) + 1u) * 6u) {
                const float dt_seed = (dt > 0.0f)
                    ? dt
                    : ((ws.previous_warm_dt > 0.0f) ? ws.previous_warm_dt : 1.0f);
                for (int32_t offset = 0; offset < n; offset += 3) {
                    const size_t j = static_cast<size_t>(id + offset);
                    const Vec3f force(ws.warm_lambda[j], ws.warm_lambda[j + 1u], ws.warm_lambda[j + 2u]);
                    const int32_t lim = std::min(offset + 3, n);
                    for (int32_t a = offset; a < lim; ++a) {
                        const float scale = ws.closure_row_scale[static_cast<size_t>(c) * 6u + static_cast<size_t>(a)];
                        if (!(scale > 0.0f) || !(matrix[a * n + a] > 0.0f)) continue;
                        const Vec3f& axis = ws.closure_basis[static_cast<size_t>(c) * 6u + static_cast<size_t>(a)];
                        r.lambda[static_cast<size_t>(first + a)] = dot(axis, force) * dt_seed / scale;
                    }
                }
            }

            first = end;
        }
    }
}

void closure_block_sweep(
    const ModelData& m, const Options& opt, Workspace& ws, WorldRows& r,
    int32_t world, bool unbiased, std::vector<float>& v, float& sweep_max_dv
) {
    (void)world;
    if (r.closure_end <= r.limit_end) return;
    const float* rhs_arr = unbiased ? r.rhs_unbiased.data() : r.rhs.data();
    const int32_t closure_pair_base = ws.contact_pair_warm_capacity * WarmLayout::kRowsPerPair;

    float residual[6];
    float delta[6];

    int32_t first = r.limit_end;
    while (first < r.closure_end) {
        const int32_t encoded_end = r.parent[static_cast<size_t>(first)];
        const int32_t end = std::min(std::max(encoded_end, first + 1), r.closure_end);
        const int32_t n = end - first;
        const int32_t id = r.row_identity[static_cast<size_t>(first)];
        const int32_t c = (id - closure_pair_base) / 6;
        if (c < 0 || static_cast<size_t>(c) >= m.closure_body_a.size() || closure_is_factored(ws, c)) {
            first = end;
            continue;
        }
        const float* fac = ws.closure_factors.data() + static_cast<size_t>(c) * 36u;
        for (int32_t a = 0; a < n; ++a) {
            const int32_t row_a = first + a;
            const size_t rau = static_cast<size_t>(row_a);
            residual[a] = row_dot_velocity(r, row_a, v.data()) + rhs_arr[row_a] + r.mu[rau] * r.lambda[rau];
        }
        for (int32_t a = 0; a < n; ++a) {
            if (!(fac[a * n + a] > 0.0f)) {
                delta[a] = 0.0f;
                continue;
            }
            float sum = -residual[a];
            for (int32_t k = 0; k < a; ++k) {
                sum -= fac[a * n + k] * delta[k];
            }
            delta[a] = sum / fac[a * n + a];
        }
        for (int32_t a = n - 1; a >= 0; --a) {
            if (!(fac[a * n + a] > 0.0f)) {
                delta[a] = 0.0f;
                continue;
            }
            float sum = delta[a];
            for (int32_t k = a + 1; k < n; ++k) {
                sum -= fac[k * n + a] * delta[k];
            }
            delta[a] = sum / fac[a * n + a];
        }
        for (int32_t a = 0; a < n; ++a) {
            const float applied = opt.omega * delta[a];
            if (applied == 0.0f) continue;
            const int32_t row_a = first + a;
            const size_t rau = static_cast<size_t>(row_a);
            r.lambda[rau] += applied;
            sweep_max_dv = std::max(sweep_max_dv, std::fabs(applied) * r.diag[rau]);
            apply_row_impulse(r, row_a, applied, v.data(), false);
        }
        first = end;
    }
}

void evaluate_closure_fracture(
    const ModelData& m, float dt, Workspace& ws, RowStorage& /*rows*/
) {
    bool any_finite = false;
    for (float f : m.closure_fracture) {
        if (std::isfinite(f)) {
            any_finite = true;
            break;
        }
    }
    if (!any_finite) return;

    const int32_t base = ws.contact_pair_warm_capacity * WarmLayout::kRowsPerPair;
    const float inv_dt = 1.0f / std::max(dt, std::numeric_limits<float>::denorm_min());
    const size_t nc = m.closure_body_a.size();
    for (size_t c = 0; c < nc; ++c) {
        if (ws.closure_broken[c] != 0) continue;
        if (c >= m.closure_fracture.size()) continue;
        const float threshold = m.closure_fracture[c];
        if (!std::isfinite(threshold)) continue;
        const size_t id = static_cast<size_t>(base) + c * 6u;
        if (id + 6u > ws.warm_lambda.size()) continue;
        float mag_sq = 0.0f;
        if (c < m.closure_fracture_linear.size() && m.closure_fracture_linear[c] != 0) {
            for (size_t axis = 0; axis < 3u; ++axis) {
                const float force = ws.warm_lambda[id + axis] * ws.closure_row_scale[c * 6u + axis] * inv_dt;
                mag_sq += force * force;
            }
        }
        const bool has_angular =
            (c < m.closure_lock_rot.size() && m.closure_lock_rot[c] != 0) ||
            (c < m.closure_hinge_axis_a.size() &&
             (m.closure_hinge_axis_a[c].x != 0.0f ||
              m.closure_hinge_axis_a[c].y != 0.0f ||
              m.closure_hinge_axis_a[c].z != 0.0f)) ||
            (c < m.closure_is_cable.size() && m.closure_is_cable[c] != 0) ||
            (c < m.closure_armature.size() && m.closure_armature[c] > 0.0f) ||
            (c < m.closure_damping.size() && m.closure_damping[c] > 0.0f);
        if (has_angular) {
            for (size_t axis = 3u; axis < 6u; ++axis) {
                const float torque = ws.warm_lambda[id + axis] * ws.closure_row_scale[c * 6u + axis] * inv_dt;
                mag_sq += torque * torque;
            }
        }
        if (mag_sq > threshold * threshold) {
            ws.closure_broken[c] = 1;
            for (size_t axis = 0; axis < 6u; ++axis) {
                ws.warm_lambda[id + axis] = 0.0f;
            }
        }
    }
}

void transfer_closure_loads(
    const ModelData& m, const Options& opt, float dt, Workspace& ws,
    RowStorage& rows, bool storing
) {
    if (!opt.closure_warmstart || m.closure_body_a.empty()) return;
    const size_t nc = m.closure_body_a.size();
    if (ws.closure_basis.size() < nc * 6u || ws.closure_row_scale.size() < nc * 6u) return;

    const int32_t base = ws.contact_pair_warm_capacity * WarmLayout::kRowsPerPair;
    for (int32_t w = 0; w < m.world_count; ++w) {
        WorldRows& r = rows.worlds[static_cast<size_t>(w)];
        int32_t first = r.limit_end;
        while (first < r.closure_end) {
            const int32_t end = std::min(std::max(r.parent[static_cast<size_t>(first)], first + 1), r.closure_end);
            const int32_t n = end - first;
            const int32_t id = r.row_identity[static_cast<size_t>(first)];
            const int32_t c = (id - base) / 6;
            if (c < 0 || static_cast<size_t>(c) >= nc ||
                id < 0 || static_cast<size_t>(id + 6) > ws.warm_lambda.size()) {
                first = end;
                continue;
            }
            const size_t cu = static_cast<size_t>(c);
            if (closure_is_factored(ws, c) || ws.closure_broken[cu] != 0) {
                if (storing) {
                    for (int32_t a = 0; a < 6; ++a) {
                        ws.warm_lambda[static_cast<size_t>(id + a)] = 0.0f;
                    }
                }
                first = end;
                continue;
            }
            const float* fac = ws.closure_factors.data() + cu * 36u;
            for (int32_t offset = 0; offset < n; offset += 3) {
                const size_t j = static_cast<size_t>(id + offset);
                Vec3f force = storing
                    ? Vec3f::zero()
                    : Vec3f(ws.warm_lambda[j], ws.warm_lambda[j + 1u], ws.warm_lambda[j + 2u]);
                const int32_t lim = std::min(offset + 3, n);
                for (int32_t a = offset; a < lim; ++a) {
                    const float scale = ws.closure_row_scale[cu * 6u + static_cast<size_t>(a)];
                    if (!(scale > 0.0f) || !(fac[a * n + a] > 0.0f)) continue;
                    const Vec3f& axis = ws.closure_basis[cu * 6u + static_cast<size_t>(a)];
                    if (storing) {
                        force += axis * (r.lambda[static_cast<size_t>(first + a)] * scale / dt);
                    } else {
                        r.lambda[static_cast<size_t>(first + a)] = dot(axis, force) * dt / scale;
                    }
                }
                if (storing) {
                    ws.warm_lambda[j + 0u] = force.x;
                    ws.warm_lambda[j + 1u] = force.y;
                    ws.warm_lambda[j + 2u] = force.z;
                }
            }
            first = end;
        }
    }
}

}  // namespace steel_ref
