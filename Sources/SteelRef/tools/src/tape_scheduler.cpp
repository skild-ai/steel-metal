// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#include "steel_ref/tools/trace_scalar.hpp"
#include "tools_internal.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <utility>
#include <vector>

namespace steel_ref {

namespace tools_detail {

void compute_liveness(
    const TraceTape& tape,
    std::vector<uint8_t>& live,
    std::vector<uint8_t>& in_used,
    bool& need_expm1,
    bool& need_log1p
) {
    const auto& nodes = tape.nodes();
    const auto& calls = tape.calls();
    const auto& loops = tape.loops();
    const auto& outputs = tape.outputs();

    live.assign(nodes.size(), 0);
    for (const auto& out : outputs) {
        if (out.node_id < nodes.size()) live[out.node_id] = 1;
    }

    std::vector<uint8_t> call_live(calls.size(), 0);
    std::vector<uint8_t> loop_live(loops.size(), 0);

    for (size_t i = nodes.size(); i > 0; --i) {
        const size_t idx = i - 1;
        if (!live[idx]) continue;
        const TraceNode& n = nodes[idx];
        if (n.op == TraceOp::CallResult) {
            if (n.a < calls.size() && !call_live[n.a]) {
                call_live[n.a] = 1;
                for (uint32_t arg : calls[n.a].args) {
                    if (arg < nodes.size()) live[arg] = 1;
                }
            }
            continue;
        }
        if (n.op == TraceOp::LoopResult) {
            if (n.a < loops.size() && !loop_live[n.a]) {
                loop_live[n.a] = 1;
                for (uint32_t s : loops[n.a].init_state) {
                    if (s < nodes.size()) live[s] = 1;
                }
                for (uint32_t inv : loops[n.a].invariant_inputs) {
                    if (inv < nodes.size()) live[inv] = 1;
                }
            }
            continue;
        }
        const int arity = op_arity(n.op);
        if (arity >= 1 && n.a < nodes.size()) live[n.a] = 1;
        if (arity >= 2 && n.b < nodes.size()) live[n.b] = 1;
        if (arity >= 3 && n.c < nodes.size()) live[n.c] = 1;
    }

    in_used.assign(tape.input_slots().size(), 0);
    need_expm1 = false;
    need_log1p = false;
    for (size_t i = 0; i < nodes.size(); ++i) {
        if (!live[i]) continue;
        const TraceNode& n = nodes[i];
        if (n.op == TraceOp::Input && n.input_slot < in_used.size()) in_used[n.input_slot] = 1;
        if (n.op == TraceOp::Expm1) need_expm1 = true;
        if (n.op == TraceOp::Log1p) need_log1p = true;
    }
    for (size_t l = 0; l < loops.size(); ++l) {
        if (!loop_live[l]) continue;
        if (loops[l].trip_count_input_slot < in_used.size()) {
            in_used[loops[l].trip_count_input_slot] = 1;
        }
        if (loops[l].body) {
            std::vector<uint8_t> bl, bi;
            bool be = false, blog = false;
            compute_liveness(*loops[l].body, bl, bi, be, blog);
            need_expm1 = need_expm1 || be;
            need_log1p = need_log1p || blog;
        }
    }
}

bool validate_tape_slot_bounds(const TraceTape& tape) noexcept {
    const auto& in_slots = tape.input_slots();
    const auto& out_slots = tape.output_slots();
    const auto& nodes = tape.nodes();

    for (const auto& n : nodes) {
        if (n.op == TraceOp::Input) {
            if (n.input_slot >= in_slots.size() || n.input_index >= in_slots[n.input_slot].size) {
                return false;
            }
        }
    }
    for (const auto& lp : tape.loops()) {
        if (lp.trip_count_input_slot != UINT32_MAX) {
            if (lp.trip_count_input_slot >= in_slots.size() ||
                lp.trip_count_input_index >= in_slots[lp.trip_count_input_slot].size) {
                return false;
            }
        }
        if (lp.body && !validate_tape_slot_bounds(*lp.body)) {
            return false;
        }
    }
    for (const auto& out : tape.outputs()) {
        if (out.slot >= out_slots.size() ||
            out.index >= out_slots[out.slot].size ||
            out.node_id >= nodes.size()) {
            return false;
        }
    }
    return true;
}

bool tape_inputs_fit(const TraceTape& tape, size_t expected_slots) noexcept {
    if (tape.input_slots().size() != expected_slots) return false;
    return validate_tape_slot_bounds(tape);
}

}  // namespace tools_detail

namespace {

using tools_detail::compute_liveness;
using tools_detail::op_arity;

size_t estimate_peak_live_values_impl(
    const TraceTape& tape,
    const std::vector<uint32_t>* order,
    const std::vector<size_t>* precomputed_loop_extras
) {
    const auto& nodes = tape.nodes();
    const auto& calls = tape.calls();
    const auto& loops = tape.loops();

    std::vector<uint8_t> live, in_used;
    bool de = false, dl = false;
    compute_liveness(tape, live, in_used, de, dl);

    std::vector<uint32_t> default_order;
    const std::vector<uint32_t>& seq = [&]() -> const std::vector<uint32_t>& {
        if (order != nullptr) return *order;
        default_order.reserve(nodes.size());
        for (uint32_t i = 0; i < static_cast<uint32_t>(nodes.size()); ++i) {
            if (live[i] && nodes[i].op != TraceOp::Const) default_order.push_back(i);
        }
        return default_order;
    }();

    std::vector<uint32_t> last_use(nodes.size(), 0);
    std::vector<uint8_t> call_touched(calls.size(), 0);
    std::vector<uint8_t> loop_touched(loops.size(), 0);
    std::vector<size_t> loop_exec_extra(seq.size(), 0);

    for (uint32_t p = 0; p < static_cast<uint32_t>(seq.size()); ++p) {
        const uint32_t i = seq[p];
        if (i >= nodes.size()) continue;
        last_use[i] = std::max(last_use[i], p);
        const TraceNode& n = nodes[i];
        auto touch = [&](uint32_t dep) {
            if (dep < nodes.size() && live[dep] && nodes[dep].op != TraceOp::Const) {
                last_use[dep] = std::max(last_use[dep], p);
            }
        };
        if (n.op == TraceOp::CallResult) {
            if (n.a < calls.size() && !call_touched[n.a]) {
                call_touched[n.a] = 1;
                for (uint32_t arg : calls[n.a].args) touch(arg);
            }
        } else if (n.op == TraceOp::LoopResult) {
            if (n.a < loops.size() && !loop_touched[n.a]) {
                loop_touched[n.a] = 1;
                const TraceLoop& lp = loops[n.a];
                for (uint32_t s : lp.init_state) touch(s);
                for (uint32_t inv : lp.invariant_inputs) touch(inv);
                if (precomputed_loop_extras != nullptr && n.a < precomputed_loop_extras->size()) {
                    loop_exec_extra[p] = (*precomputed_loop_extras)[n.a];
                } else {
                    size_t body_peak = 0;
                    if (lp.body) {
                        if (order != nullptr) {
                            const auto body_sched = compute_live_range_schedule(*lp.body);
                            body_peak = estimate_peak_live_values(*lp.body, &body_sched);
                        } else {
                            body_peak = estimate_peak_live_values(*lp.body, nullptr);
                        }
                    }
                    loop_exec_extra[p] = body_peak + 2u * lp.init_state.size() + lp.invariant_inputs.size();
                }
            }
        } else {
            const int arity = op_arity(n.op);
            if (arity >= 1) touch(n.a);
            if (arity >= 2) touch(n.b);
            if (arity >= 3) touch(n.c);
        }
    }

    std::vector<int32_t> delta(seq.size() + 2u, 0);
    for (uint32_t p = 0; p < static_cast<uint32_t>(seq.size()); ++p) {
        const uint32_t i = seq[p];
        if (i >= nodes.size()) continue;
        ++delta[p];
        const uint32_t die = std::min(last_use[i] + 1u, static_cast<uint32_t>(seq.size() + 1u));
        --delta[die];
    }

    int64_t cur = 0;
    int64_t peak = 0;
    for (size_t p = 0; p < seq.size(); ++p) {
        cur += delta[p];
        const int64_t at_p = cur + static_cast<int64_t>(loop_exec_extra[p]);
        if (at_p > peak) peak = at_p;
    }
    return static_cast<size_t>(std::max<int64_t>(peak, 0));
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// Live-Range-Minimizing DAG Scheduler & Register-Pressure Estimator
// ════════════════════════════════════════════════════════════════════════════

std::vector<uint32_t> compute_live_range_schedule(const TraceTape& tape) {
    const auto& nodes = tape.nodes();
    const auto& calls = tape.calls();
    const auto& loops = tape.loops();
    const auto& outputs = tape.outputs();

    std::vector<uint8_t> live, in_used;
    bool de = false, dl = false;
    compute_liveness(tape, live, in_used, de, dl);

    struct Unit {
        std::vector<uint32_t> member_nodes;
        std::vector<uint32_t> deps;
        uint32_t min_orig_id = UINT32_MAX;
    };

    std::vector<int32_t> node_to_unit(nodes.size(), -1);
    std::vector<int32_t> call_to_unit(calls.size(), -1);
    std::vector<int32_t> loop_to_unit(loops.size(), -1);
    std::vector<Unit> units;
    units.reserve(nodes.size());

    auto add_dep = [&](Unit& u, uint32_t dep) {
        if (dep >= nodes.size() || !live[dep] || nodes[dep].op == TraceOp::Const) return;
        for (uint32_t ex : u.deps) {
            if (ex == dep) return;
        }
        u.deps.push_back(dep);
    };

    for (uint32_t i = 0; i < static_cast<uint32_t>(nodes.size()); ++i) {
        if (!live[i] || nodes[i].op == TraceOp::Const) continue;
        const TraceNode& n = nodes[i];
        if (n.op == TraceOp::CallResult && n.a < call_to_unit.size()) {
            int32_t uid = call_to_unit[n.a];
            if (uid < 0) {
                uid = static_cast<int32_t>(units.size());
                call_to_unit[n.a] = uid;
                units.push_back(Unit{});
                for (uint32_t arg : calls[n.a].args) add_dep(units.back(), arg);
            }
            units[static_cast<size_t>(uid)].member_nodes.push_back(i);
            units[static_cast<size_t>(uid)].min_orig_id =
                std::min(units[static_cast<size_t>(uid)].min_orig_id, i);
            node_to_unit[i] = uid;
        } else if (n.op == TraceOp::LoopResult && n.a < loop_to_unit.size()) {
            int32_t uid = loop_to_unit[n.a];
            if (uid < 0) {
                uid = static_cast<int32_t>(units.size());
                loop_to_unit[n.a] = uid;
                units.push_back(Unit{});
                for (uint32_t s : loops[n.a].init_state) add_dep(units.back(), s);
                for (uint32_t inv : loops[n.a].invariant_inputs) add_dep(units.back(), inv);
            }
            units[static_cast<size_t>(uid)].member_nodes.push_back(i);
            units[static_cast<size_t>(uid)].min_orig_id =
                std::min(units[static_cast<size_t>(uid)].min_orig_id, i);
            node_to_unit[i] = uid;
        } else {
            const int32_t uid = static_cast<int32_t>(units.size());
            Unit u;
            u.member_nodes.push_back(i);
            u.min_orig_id = i;
            const int arity = op_arity(n.op);
            if (arity >= 1) add_dep(u, n.a);
            if (arity >= 2) add_dep(u, n.b);
            if (arity >= 3) add_dep(u, n.c);
            units.push_back(std::move(u));
            node_to_unit[i] = uid;
        }
    }

    const size_t nu = units.size();
    std::vector<std::vector<uint32_t>> dep_units_of(nu);
    std::vector<std::vector<uint32_t>> consumers(nu);
    std::vector<uint32_t> init_in_degree(nu, 0);
    std::vector<uint32_t> init_uses(nodes.size(), 0);

    for (size_t u = 0; u < nu; ++u) {
        for (uint32_t dep_node : units[u].deps) {
            ++init_uses[dep_node];
            const int32_t du = node_to_unit[dep_node];
            if (du >= 0 && static_cast<size_t>(du) != u) {
                bool dup = false;
                for (uint32_t ex : dep_units_of[u]) {
                    if (ex == static_cast<uint32_t>(du)) { dup = true; break; }
                }
                if (!dup) {
                    dep_units_of[u].push_back(static_cast<uint32_t>(du));
                    consumers[static_cast<size_t>(du)].push_back(static_cast<uint32_t>(u));
                    ++init_in_degree[u];
                }
            }
        }
    }

    std::vector<size_t> loop_extras(loops.size(), 0);
    for (size_t lid = 0; lid < loops.size(); ++lid) {
        const TraceLoop& lp = loops[lid];
        size_t body_peak = 0;
        if (lp.body) {
            const auto body_sched = compute_live_range_schedule(*lp.body);
            body_peak = estimate_peak_live_values(*lp.body, &body_sched);
        }
        loop_extras[lid] = body_peak + 2u * lp.init_state.size() + lp.invariant_inputs.size();
    }

    // Candidate 0: natural topological order (guaranteed baseline).
    std::vector<uint32_t> best_schedule;
    best_schedule.reserve(nodes.size());
    for (uint32_t i = 0; i < static_cast<uint32_t>(nodes.size()); ++i) {
        if (live[i] && nodes[i].op != TraceOp::Const) best_schedule.push_back(i);
    }
    size_t best_peak = estimate_peak_live_values_impl(tape, &best_schedule, &loop_extras);

    // Candidate 1: Bottom-up Sethi-Ullman / Ershov-number postorder DFS from outputs.
    {
        std::vector<uint32_t> reg_need(nu, 1u);
        std::vector<uint32_t> topo_in = init_in_degree;
        std::vector<uint32_t> q;
        q.reserve(nu);
        for (uint32_t u = 0; u < static_cast<uint32_t>(nu); ++u) {
            if (topo_in[u] == 0u) q.push_back(u);
        }
        std::vector<uint32_t> tmp_needs;
        for (size_t qi = 0; qi < q.size(); ++qi) {
            const uint32_t u = q[qi];
            if (dep_units_of[u].empty()) {
                reg_need[u] = static_cast<uint32_t>(std::max<size_t>(1u, units[u].member_nodes.size()));
            } else {
                tmp_needs.clear();
                for (uint32_t du : dep_units_of[u]) tmp_needs.push_back(reg_need[du]);
                std::sort(tmp_needs.begin(), tmp_needs.end(), std::greater<uint32_t>());
                uint32_t need = 0u;
                for (size_t k = 0; k < tmp_needs.size(); ++k) {
                    need = std::max(need, tmp_needs[k] + static_cast<uint32_t>(k));
                }
                reg_need[u] = std::max(need, static_cast<uint32_t>(units[u].member_nodes.size()));
            }
            for (uint32_t cu : consumers[u]) {
                if (--topo_in[cu] == 0u) q.push_back(cu);
            }
        }

        std::vector<uint32_t> roots;
        std::vector<uint8_t> is_root(nu, 0);
        for (const auto& out : outputs) {
            if (out.node_id < nodes.size()) {
                const int32_t ru = node_to_unit[out.node_id];
                if (ru >= 0 && !is_root[static_cast<size_t>(ru)]) {
                    is_root[static_cast<size_t>(ru)] = 1;
                    roots.push_back(static_cast<uint32_t>(ru));
                }
            }
        }
        for (uint32_t u = 0; u < static_cast<uint32_t>(nu); ++u) {
            if (consumers[u].empty() && !is_root[u]) {
                is_root[u] = 1;
                roots.push_back(u);
            }
        }

        auto try_dfs_root_order = [&](const std::vector<uint32_t>& root_order) {
            std::vector<uint8_t> visited(nu, 0);
            std::vector<uint8_t> emitted_u(nu, 0);
            std::vector<uint32_t> dfs_sched;
            dfs_sched.reserve(nodes.size());

            struct Frame { uint32_t u; size_t child_idx; std::vector<uint32_t> sorted_deps; };
            std::vector<Frame> stack;
            stack.reserve(256);

            auto make_frame = [&](uint32_t u) -> Frame {
                Frame f;
                f.u = u;
                f.child_idx = 0;
                f.sorted_deps = dep_units_of[u];
                std::sort(f.sorted_deps.begin(), f.sorted_deps.end(), [&](uint32_t x, uint32_t y) {
                    if (reg_need[x] != reg_need[y]) return reg_need[x] > reg_need[y];
                    return units[x].min_orig_id < units[y].min_orig_id;
                });
                return f;
            };

            for (uint32_t root : root_order) {
                if (visited[root]) continue;
                visited[root] = 1;
                stack.push_back(make_frame(root));
                while (!stack.empty()) {
                    Frame& top = stack.back();
                    if (top.child_idx < top.sorted_deps.size()) {
                        const uint32_t du = top.sorted_deps[top.child_idx++];
                        if (!visited[du]) {
                            visited[du] = 1;
                            stack.push_back(make_frame(du));
                        }
                    } else {
                        const uint32_t u = top.u;
                        stack.pop_back();
                        if (!emitted_u[u]) {
                            emitted_u[u] = 1;
                            for (uint32_t nid : units[u].member_nodes) dfs_sched.push_back(nid);
                        }
                    }
                }
            }
            if (dfs_sched.size() == best_schedule.size()) {
                const size_t dfs_peak = estimate_peak_live_values_impl(tape, &dfs_sched, &loop_extras);
                if (dfs_peak < best_peak) {
                    best_peak = dfs_peak;
                    best_schedule = std::move(dfs_sched);
                }
            }
        };

        try_dfs_root_order(roots);

        {
            std::vector<uint32_t> sorted_roots = roots;
            std::sort(sorted_roots.begin(), sorted_roots.end(), [&](uint32_t x, uint32_t y) {
                if (reg_need[x] != reg_need[y]) return reg_need[x] < reg_need[y];
                return units[x].min_orig_id < units[y].min_orig_id;
            });
            try_dfs_root_order(sorted_roots);
        }

        if (!roots.empty() && roots.size() <= 768u && nu <= 32768u) {
            std::vector<uint32_t> seen_stamp(nu, 0);
            std::vector<uint32_t> bnd_stamp(nu, 0);
            std::vector<uint32_t> bnd_hits(nu, 0);
            uint32_t cur_stamp = 0;
            std::vector<uint32_t> work_stack;
            work_stack.reserve(256);
            std::vector<uint32_t> mark_stack;
            mark_stack.reserve(256);

            for (int mode = 0; mode < 2; ++mode) {
                std::vector<uint8_t> done_u(nu, 0);
                std::vector<uint32_t> rem_cons(nu, 0);
                for (size_t u = 0; u < nu; ++u) {
                    rem_cons[u] = static_cast<uint32_t>(consumers[u].size());
                }

                auto score_root = [&](uint32_t r) -> int64_t {
                    if (done_u[r]) return std::numeric_limits<int64_t>::min() / 4;
                    ++cur_stamp;
                    if (cur_stamp == 0u) {
                        std::fill(seen_stamp.begin(), seen_stamp.end(), 0u);
                        std::fill(bnd_stamp.begin(), bnd_stamp.end(), 0u);
                        cur_stamp = 1u;
                    }
                    uint32_t new_cnt = 0u;
                    uint32_t freed_live = 0u;
                    uint32_t touched_live = 0u;
                    work_stack.clear();
                    work_stack.push_back(r);
                    seen_stamp[r] = cur_stamp;
                    while (!work_stack.empty()) {
                        const uint32_t u = work_stack.back();
                        work_stack.pop_back();
                        ++new_cnt;
                        if (new_cnt > 4096u) {
                            return static_cast<int64_t>(new_cnt) * 4;
                        }
                        for (uint32_t du : dep_units_of[u]) {
                            if (done_u[du]) {
                                const bool is_in =
                                    units[du].member_nodes.size() == 1u &&
                                    nodes[units[du].member_nodes[0]].op == TraceOp::Input;
                                if (bnd_stamp[du] != cur_stamp) {
                                    bnd_stamp[du] = cur_stamp;
                                    bnd_hits[du] = 1u;
                                    if (!is_in && rem_cons[du] > 0u) ++touched_live;
                                } else {
                                    ++bnd_hits[du];
                                }
                                if (rem_cons[du] > 0u && bnd_hits[du] == rem_cons[du]) {
                                    ++freed_live;
                                }
                            } else if (seen_stamp[du] != cur_stamp) {
                                seen_stamp[du] = cur_stamp;
                                work_stack.push_back(du);
                            }
                        }
                    }
                    if (mode == 0) {
                        return static_cast<int64_t>(new_cnt)
                             - static_cast<int64_t>(freed_live) * 32
                             - static_cast<int64_t>(touched_live) * 4;
                    }
                    return static_cast<int64_t>(new_cnt)
                         - static_cast<int64_t>(freed_live) * 256
                         - static_cast<int64_t>(touched_live) * 48;
                };

                std::vector<uint32_t> clustered_roots;
                clustered_roots.reserve(roots.size());
                std::vector<uint8_t> root_picked(roots.size(), 0);

                for (size_t picked = 0; picked < roots.size(); ++picked) {
                    size_t best_ri = 0;
                    int64_t best_score = std::numeric_limits<int64_t>::max();
                    for (size_t ri = 0; ri < roots.size(); ++ri) {
                        if (root_picked[ri]) continue;
                        const int64_t sc = score_root(roots[ri]);
                        if (sc < best_score) {
                            best_score = sc;
                            best_ri = ri;
                            if (done_u[roots[ri]]) break;
                        }
                    }
                    root_picked[best_ri] = 1;
                    const uint32_t chosen_root = roots[best_ri];
                    clustered_roots.push_back(chosen_root);
                    if (!done_u[chosen_root]) {
                        mark_stack.clear();
                        mark_stack.push_back(chosen_root);
                        done_u[chosen_root] = 1;
                        while (!mark_stack.empty()) {
                            const uint32_t u = mark_stack.back();
                            mark_stack.pop_back();
                            for (uint32_t du : dep_units_of[u]) {
                                if (rem_cons[du] > 0u) --rem_cons[du];
                                if (!done_u[du]) {
                                    done_u[du] = 1;
                                    mark_stack.push_back(du);
                                }
                            }
                        }
                    }
                }
                try_dfs_root_order(clustered_roots);
            }
        }
    }

    // Candidate 2: Urgency-weighted min-live list scheduler.
    {
        std::vector<uint32_t> in_degree = init_in_degree;
        std::vector<uint32_t> remaining_uses = init_uses;
        std::vector<uint32_t> ready;
        ready.reserve(nu);
        for (uint32_t u = 0; u < static_cast<uint32_t>(nu); ++u) {
            if (in_degree[u] == 0u) ready.push_back(u);
        }

        std::vector<uint32_t> list_sched;
        list_sched.reserve(nodes.size());

        while (!ready.empty()) {
            size_t best_pos = 0;
            int32_t best_gain = std::numeric_limits<int32_t>::min();
            int32_t best_urgency = -1;
            int32_t best_fanout = std::numeric_limits<int32_t>::max();
            uint32_t best_orig = UINT32_MAX;

            const size_t scan_limit = ready.size() > 512u ? 512u : ready.size();
            const size_t start_idx = ready.size() - scan_limit;
            for (size_t ri = start_idx; ri < ready.size(); ++ri) {
                const uint32_t u = ready[ri];
                const Unit& unit = units[u];
                int32_t freed = 0;
                int32_t urgency = 0;
                for (uint32_t dep : unit.deps) {
                    const uint32_t ru = remaining_uses[dep];
                    if (ru == 1u) ++freed;
                    if (ru > 0u) urgency += static_cast<int32_t>(1024u / ru);
                }
                const bool is_leaf_out = consumers[u].empty();
                const bool is_pure_input =
                    unit.member_nodes.size() == 1u && nodes[unit.member_nodes[0]].op == TraceOp::Input;
                const int32_t created = is_leaf_out
                    ? 0
                    : (static_cast<int32_t>(unit.member_nodes.size()) + (is_pure_input ? 1 : 0));
                const int32_t gain = freed - created;
                const int32_t fanout = static_cast<int32_t>(consumers[u].size());

                if (gain > best_gain ||
                    (gain == best_gain && urgency > best_urgency) ||
                    (gain == best_gain && urgency == best_urgency && fanout < best_fanout) ||
                    (gain == best_gain && urgency == best_urgency && fanout == best_fanout &&
                     unit.min_orig_id < best_orig)) {
                    best_gain = gain;
                    best_urgency = urgency;
                    best_fanout = fanout;
                    best_orig = unit.min_orig_id;
                    best_pos = ri;
                }
            }

            const uint32_t chosen = ready[best_pos];
            ready[best_pos] = ready.back();
            ready.pop_back();

            const Unit& unit = units[chosen];
            for (uint32_t dep : unit.deps) {
                if (remaining_uses[dep] > 0u) --remaining_uses[dep];
            }
            for (uint32_t nid : unit.member_nodes) {
                list_sched.push_back(nid);
            }
            for (uint32_t cu : consumers[chosen]) {
                if (--in_degree[cu] == 0u) {
                    ready.push_back(cu);
                }
            }
        }
        if (list_sched.size() == best_schedule.size()) {
            const size_t list_peak = estimate_peak_live_values_impl(tape, &list_sched, &loop_extras);
            if (list_peak < best_peak) {
                best_peak = list_peak;
                best_schedule = std::move(list_sched);
            }
        }
    }

    return best_schedule;
}

size_t estimate_peak_live_values(
    const TraceTape& tape,
    const std::vector<uint32_t>* order
) {
    return estimate_peak_live_values_impl(tape, order, nullptr);
}

TraceTapeStats compute_tape_stats(const TraceTape& tape) {
    TraceTapeStats st;
    st.total_nodes = tape.nodes().size();
    st.output_count = tape.outputs().size();
    st.loop_count = tape.loops().size();
    st.call_count = tape.calls().size();
    for (const auto& n : tape.nodes()) {
        switch (n.op) {
            case TraceOp::Const:
                ++st.const_nodes;
                break;
            case TraceOp::Input:
                ++st.input_nodes;
                break;
            case TraceOp::Sqrt:
            case TraceOp::Rsqrt:
            case TraceOp::Sin:
            case TraceOp::Cos:
            case TraceOp::Atan2:
            case TraceOp::Exp:
            case TraceOp::Expm1:
            case TraceOp::Log:
            case TraceOp::Log1p:
            case TraceOp::Pow:
                ++st.trans_nodes;
                break;
            case TraceOp::Select:
                ++st.select_nodes;
                break;
            default:
                ++st.arith_nodes;
                break;
        }
    }
    for (const auto& lp : tape.loops()) {
        if (lp.body) st.loop_body_nodes += lp.body->nodes().size();
    }
    st.peak_live_values = estimate_peak_live_values(tape, nullptr);
    const auto sched = compute_live_range_schedule(tape);
    st.scheduled_peak_live_values = estimate_peak_live_values(tape, &sched);
    return st;
}

}  // namespace steel_ref
