// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#include "steel_ref/tools/trace_scalar.hpp"
#include "tools_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <utility>
#include <vector>

namespace steel_ref {

namespace {

using tools_detail::op_arity;
using tools_detail::op_is_bool;

template <typename F>
void evaluate_tape_impl(
    const TraceTape& tape,
    const F* const* inputs,
    F* const* outputs,
    const TraceCallHandler& call_handler
) {
    const auto& nodes = tape.nodes();
    const auto& calls = tape.calls();
    const auto& loops = tape.loops();

    std::vector<F> val(nodes.size(), F(0));
    std::vector<uint8_t> call_done(calls.size(), 0);
    std::vector<std::vector<F>> call_results(calls.size());
    std::vector<uint8_t> loop_done(loops.size(), 0);
    std::vector<std::vector<F>> loop_results(loops.size());

    for (size_t i = 0; i < nodes.size(); ++i) {
        const TraceNode& n = nodes[i];
        switch (n.op) {
            case TraceOp::Const:
                val[i] = static_cast<F>(n.imm);
                break;
            case TraceOp::Input:
                if (inputs != nullptr &&
                    n.input_slot < tape.input_slots().size() &&
                    inputs[n.input_slot] != nullptr) {
                    val[i] = inputs[n.input_slot][n.input_index];
                } else {
                    val[i] = F(0);
                }
                break;
            case TraceOp::Add:    val[i] = val[n.a] + val[n.b]; break;
            case TraceOp::Sub:    val[i] = val[n.a] - val[n.b]; break;
            case TraceOp::Mul:    val[i] = val[n.a] * val[n.b]; break;
            case TraceOp::Div:    val[i] = val[n.a] / val[n.b]; break;
            case TraceOp::Neg:    val[i] = -val[n.a]; break;
            case TraceOp::Sqrt:   val[i] = std::sqrt(val[n.a]); break;
            case TraceOp::Rsqrt:  val[i] = static_cast<F>(1) / std::sqrt(val[n.a]); break;
            case TraceOp::Abs:    val[i] = std::fabs(val[n.a]); break;
            case TraceOp::Sin:    val[i] = std::sin(val[n.a]); break;
            case TraceOp::Cos:    val[i] = std::cos(val[n.a]); break;
            case TraceOp::Atan2:  val[i] = std::atan2(val[n.a], val[n.b]); break;
            case TraceOp::Exp:    val[i] = std::exp(val[n.a]); break;
            case TraceOp::Expm1:  val[i] = std::expm1(val[n.a]); break;
            case TraceOp::Log:    val[i] = std::log(val[n.a]); break;
            case TraceOp::Log1p:  val[i] = std::log1p(val[n.a]); break;
            case TraceOp::Pow:    val[i] = std::pow(val[n.a], val[n.b]); break;
            case TraceOp::Floor:  val[i] = std::floor(val[n.a]); break;
            case TraceOp::Ceil:   val[i] = std::ceil(val[n.a]); break;
            case TraceOp::Min:    val[i] = val[n.a] < val[n.b] ? val[n.a] : val[n.b]; break;
            case TraceOp::Max:    val[i] = val[n.a] > val[n.b] ? val[n.a] : val[n.b]; break;
            case TraceOp::CmpLt:  val[i] = (val[n.a] < val[n.b]) ? F(1) : F(0); break;
            case TraceOp::CmpLe:  val[i] = (val[n.a] <= val[n.b]) ? F(1) : F(0); break;
            case TraceOp::CmpGt:  val[i] = (val[n.a] > val[n.b]) ? F(1) : F(0); break;
            case TraceOp::CmpGe:  val[i] = (val[n.a] >= val[n.b]) ? F(1) : F(0); break;
            case TraceOp::CmpEq:  val[i] = (val[n.a] == val[n.b]) ? F(1) : F(0); break;
            case TraceOp::CmpNe:  val[i] = (val[n.a] != val[n.b]) ? F(1) : F(0); break;
            case TraceOp::And:    val[i] = ((val[n.a] != F(0)) && (val[n.b] != F(0))) ? F(1) : F(0); break;
            case TraceOp::Or:     val[i] = ((val[n.a] != F(0)) || (val[n.b] != F(0))) ? F(1) : F(0); break;
            case TraceOp::Not:    val[i] = (val[n.a] == F(0)) ? F(1) : F(0); break;
            case TraceOp::Select: val[i] = (val[n.a] != F(0)) ? val[n.b] : val[n.c]; break;
            case TraceOp::CallResult: {
                const uint32_t cid = n.a;
                const uint32_t ridx = n.b;
                if (cid < calls.size()) {
                    if (!call_done[cid]) {
                        const TraceCall& call = calls[cid];
                        std::vector<double> dargs(call.args.size(), 0.0);
                        for (size_t k = 0; k < call.args.size(); ++k) {
                            if (call.args[k] < val.size()) {
                                dargs[k] = static_cast<double>(val[call.args[k]]);
                            }
                        }
                        std::vector<double> douts(call.output_count, 0.0);
                        if (call_handler) {
                            call_handler(call.callee, dargs.data(), dargs.size(), douts.data(), douts.size());
                        }
                        call_results[cid].resize(call.output_count, F(0));
                        for (size_t k = 0; k < call.output_count; ++k) {
                            call_results[cid][k] = static_cast<F>(douts[k]);
                        }
                        call_done[cid] = 1;
                    }
                    if (ridx < call_results[cid].size()) {
                        val[i] = call_results[cid][ridx];
                    }
                }
                break;
            }
            case TraceOp::LoopResult: {
                const uint32_t lid = n.a;
                const uint32_t sidx = n.b;
                if (lid < loops.size()) {
                    if (!loop_done[lid]) {
                        const TraceLoop& lp = loops[lid];
                        const size_t k_state = lp.init_state.size();
                        std::vector<F> st(k_state, F(0));
                        std::vector<F> next_st(k_state, F(0));
                        for (size_t k = 0; k < k_state; ++k) {
                            if (lp.init_state[k] < val.size()) st[k] = val[lp.init_state[k]];
                        }
                        std::vector<F> inv(lp.invariant_inputs.size(), F(0));
                        for (size_t k = 0; k < lp.invariant_inputs.size(); ++k) {
                            if (lp.invariant_inputs[k] < val.size()) inv[k] = val[lp.invariant_inputs[k]];
                        }
                        uint32_t trips = lp.iter_count;
                        if (lp.trip_count_input_slot != UINT32_MAX) {
                            trips = 0u;
                            if (lp.trip_count_input_slot < tape.input_slots().size() &&
                                inputs != nullptr &&
                                inputs[lp.trip_count_input_slot] != nullptr) {
                                const double raw_t = static_cast<double>(
                                    inputs[lp.trip_count_input_slot][lp.trip_count_input_index]);
                                if (std::isfinite(raw_t) && raw_t > 0.0) {
                                    trips = (raw_t < 1048576.0)
                                        ? static_cast<uint32_t>(raw_t + 0.5)
                                        : 1048576u;
                                }
                            }
                        }
                        const F dummy = F(0);
                        if (lp.body) {
                            for (uint32_t it = 0; it < trips; ++it) {
                                next_st = st;
                                const F* b_ins[2] = {
                                    k_state > 0 ? st.data() : &dummy,
                                    !inv.empty() ? inv.data() : &dummy,
                                };
                                F* b_outs[1] = {
                                    k_state > 0 ? next_st.data() : nullptr,
                                };
                                evaluate_tape_impl<F>(*lp.body, b_ins, b_outs, call_handler);
                                st.swap(next_st);
                            }
                        }
                        loop_results[lid] = std::move(st);
                        loop_done[lid] = 1;
                    }
                    if (sidx < loop_results[lid].size()) {
                        val[i] = loop_results[lid][sidx];
                    }
                }
                break;
            }
        }
    }
    for (const auto& out : tape.outputs()) {
        if (outputs != nullptr &&
            out.slot < tape.output_slots().size() &&
            outputs[out.slot] != nullptr &&
            out.node_id < val.size()) {
            outputs[out.slot][out.index] = val[out.node_id];
        }
    }
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// TraceTape IR Construction, Algebraic Rewrites, DCE & Evaluation
// ════════════════════════════════════════════════════════════════════════════

bool TraceTape::split_const_mul(uint32_t id, double& coeff, uint32_t& inner) const noexcept {
    if (id >= nodes_.size()) return false;
    const TraceNode& n = nodes_[id];
    if (n.op == TraceOp::Neg) {
        coeff = -1.0;
        inner = n.a;
        return true;
    }
    if (n.op == TraceOp::Mul) {
        double c = 0.0;
        if (is_const(n.a, &c)) {
            coeff = c;
            inner = n.b;
            return true;
        }
        if (is_const(n.b, &c)) {
            coeff = c;
            inner = n.a;
            return true;
        }
    }
    return false;
}

bool TraceTape::is_trig_square(uint32_t id, TraceOp trig_op, uint32_t& arg_out) const noexcept {
    if (id >= nodes_.size()) return false;
    const TraceNode& n = nodes_[id];
    if (n.op != TraceOp::Mul || n.a != n.b || n.a >= nodes_.size()) return false;
    uint32_t t = n.a;
    if (nodes_[t].op == TraceOp::Neg) t = nodes_[t].a;
    if (t >= nodes_.size() || nodes_[t].op != trig_op) return false;
    arg_out = nodes_[t].a;
    return true;
}

bool TraceTape::is_provably_positive(uint32_t id, int depth) const noexcept {
    if (depth >= 6 || id >= nodes_.size()) return false;
    const TraceNode& n = nodes_[id];
    switch (n.op) {
        case TraceOp::Const:
            return std::isfinite(n.imm) && n.imm > 0.0;
        case TraceOp::Sqrt:
        case TraceOp::Rsqrt:
            return is_provably_positive(n.a, depth + 1);
        case TraceOp::Add:
            return (is_provably_positive(n.a, depth + 1) && is_provably_nonneg(n.b, depth + 1)) ||
                   (is_provably_nonneg(n.a, depth + 1) && is_provably_positive(n.b, depth + 1));
        case TraceOp::Mul:
        case TraceOp::Div:
            return is_provably_positive(n.a, depth + 1) && is_provably_positive(n.b, depth + 1);
        case TraceOp::Max:
            return is_provably_positive(n.a, depth + 1) || is_provably_positive(n.b, depth + 1);
        case TraceOp::Select: {
            if (is_provably_positive(n.b, depth + 1) && is_provably_positive(n.c, depth + 1)) {
                return true;
            }
            if (n.a < nodes_.size()) {
                const TraceNode& cond = nodes_[n.a];
                double eps = 0.0;
                if (is_provably_positive(n.c, depth + 1)) {
                    if (cond.op == TraceOp::CmpGt && cond.a == n.b && is_const(cond.b, &eps) && eps >= 0.0) {
                        return true;
                    }
                    if (cond.op == TraceOp::CmpGe && cond.a == n.b && is_const(cond.b, &eps) && eps > 0.0) {
                        return true;
                    }
                    if (cond.op == TraceOp::CmpLt && cond.b == n.b && is_const(cond.a, &eps) && eps >= 0.0) {
                        return true;
                    }
                    if (cond.op == TraceOp::CmpLe && cond.b == n.b && is_const(cond.a, &eps) && eps > 0.0) {
                        return true;
                    }
                }
                if (is_provably_positive(n.b, depth + 1)) {
                    if (cond.op == TraceOp::CmpLt && cond.a == n.c && is_const(cond.b, &eps) && eps > 0.0) {
                        return true;
                    }
                    if (cond.op == TraceOp::CmpLe && cond.a == n.c && is_const(cond.b, &eps) && eps >= 0.0) {
                        return true;
                    }
                    if (cond.op == TraceOp::CmpGt && cond.b == n.c && is_const(cond.a, &eps) && eps > 0.0) {
                        return true;
                    }
                    if (cond.op == TraceOp::CmpGe && cond.b == n.c && is_const(cond.a, &eps) && eps >= 0.0) {
                        return true;
                    }
                }
            }
            return false;
        }
        default:
            return false;
    }
}

bool TraceTape::is_provably_nonneg(uint32_t id, int depth) const noexcept {
    if (depth >= 6 || id >= nodes_.size()) return false;
    if (is_provably_positive(id, depth)) return true;
    const TraceNode& n = nodes_[id];
    switch (n.op) {
        case TraceOp::Const:
            return !std::isnan(n.imm) && n.imm >= 0.0;
        case TraceOp::Abs:
        case TraceOp::Exp:
            return true;
        case TraceOp::Sqrt:
            return is_provably_nonneg(n.a, depth + 1);
        case TraceOp::Rsqrt:
            return is_provably_positive(n.a, depth + 1);
        case TraceOp::Mul:
            return (n.a == n.b) ||
                   (is_provably_nonneg(n.a, depth + 1) && is_provably_nonneg(n.b, depth + 1));
        case TraceOp::Add:
            return is_provably_nonneg(n.a, depth + 1) && is_provably_nonneg(n.b, depth + 1);
        case TraceOp::Max:
            return is_provably_nonneg(n.a, depth + 1) || is_provably_nonneg(n.b, depth + 1);
        case TraceOp::Select:
            return is_provably_nonneg(n.b, depth + 1) && is_provably_nonneg(n.c, depth + 1);
        default:
            return false;
    }
}

uint32_t TraceTape::emit_node(const TraceNode& node) {
    const ExprKey key{static_cast<uint8_t>(node.op), node.a, node.b, node.c};
    if (auto it = cse_map_.find(key); it != cse_map_.end()) {
        return it->second;
    }
    const uint32_t id = static_cast<uint32_t>(nodes_.size());
    nodes_.push_back(node);
    cse_map_.emplace(key, id);
    return id;
}

uint32_t TraceTape::make_const(double v) {
    if (v == 0.0) v = 0.0;  // Canonicalize -0.0 to +0.0
    uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    if (auto it = const_map_.find(bits); it != const_map_.end()) {
        return it->second;
    }
    const uint32_t id = static_cast<uint32_t>(nodes_.size());
    TraceNode node;
    node.op = TraceOp::Const;
    node.imm = v;
    nodes_.push_back(node);
    const_map_.emplace(bits, id);
    return id;
}

uint32_t TraceTape::make_input(uint32_t slot, uint32_t index) {
    TraceNode node;
    node.op = TraceOp::Input;
    node.a = slot;
    node.b = index;
    node.input_slot = slot;
    node.input_index = index;
    return emit_node(node);
}

uint32_t TraceTape::make_unary(TraceOp op, uint32_t a) {
    double va = 0.0;
    if (is_const(a, &va)) {
        switch (op) {
            case TraceOp::Neg: return make_const(-va);
            case TraceOp::Abs: return make_const(std::fabs(va));
            case TraceOp::Sqrt: if (va >= 0.0) return make_const(std::sqrt(va)); break;
            case TraceOp::Rsqrt: if (va > 0.0) return make_const(1.0 / std::sqrt(va)); break;
            case TraceOp::Sin: return make_const(std::sin(va));
            case TraceOp::Cos: return make_const(std::cos(va));
            case TraceOp::Exp: return make_const(std::exp(va));
            case TraceOp::Expm1: return make_const(std::expm1(va));
            case TraceOp::Log: if (va > 0.0) return make_const(std::log(va)); break;
            case TraceOp::Log1p: if (va > -1.0) return make_const(std::log1p(va)); break;
            case TraceOp::Floor: return make_const(std::floor(va));
            case TraceOp::Ceil: return make_const(std::ceil(va));
            case TraceOp::Not: return (va != 0.0) ? zero_id_ : one_id_;
            default: break;
        }
    }

    if (op == TraceOp::Neg && nodes_[a].op == TraceOp::Neg) {
        return nodes_[a].a;
    }
    if (op == TraceOp::Not && nodes_[a].op == TraceOp::Not &&
        op_is_bool(nodes_[nodes_[a].a].op)) {
        return nodes_[a].a;
    }
    if (op == TraceOp::Abs) {
        if (nodes_[a].op == TraceOp::Abs) return a;
        if (nodes_[a].op == TraceOp::Neg) return make_unary(TraceOp::Abs, nodes_[a].a);
    }

    TraceNode node;
    node.op = op;
    node.a = a;
    return emit_node(node);
}

uint32_t TraceTape::make_binary(TraceOp op, uint32_t a, uint32_t b) {
    double va = 0.0, vb = 0.0;
    const bool ca = is_const(a, &va);
    const bool cb = is_const(b, &vb);

    if (ca && cb) {
        switch (op) {
            case TraceOp::Add: return make_const(va + vb);
            case TraceOp::Sub: return make_const(va - vb);
            case TraceOp::Mul: return make_const(va * vb);
            case TraceOp::Div: if (vb != 0.0) return make_const(va / vb); break;
            case TraceOp::Atan2: return make_const(std::atan2(va, vb));
            case TraceOp::Pow: {
                const double p = std::pow(va, vb);
                if (std::isfinite(p)) return make_const(p);
                break;
            }
            case TraceOp::Min: return make_const(va < vb ? va : vb);
            case TraceOp::Max: return make_const(va > vb ? va : vb);
            case TraceOp::CmpLt: return (va < vb) ? one_id_ : zero_id_;
            case TraceOp::CmpLe: return (va <= vb) ? one_id_ : zero_id_;
            case TraceOp::CmpGt: return (va > vb) ? one_id_ : zero_id_;
            case TraceOp::CmpGe: return (va >= vb) ? one_id_ : zero_id_;
            case TraceOp::CmpEq: return (va == vb) ? one_id_ : zero_id_;
            case TraceOp::CmpNe: return (va != vb) ? one_id_ : zero_id_;
            case TraceOp::And: return ((va != 0.0) && (vb != 0.0)) ? one_id_ : zero_id_;
            case TraceOp::Or: return ((va != 0.0) || (vb != 0.0)) ? one_id_ : zero_id_;
            default: break;
        }
    }

    switch (op) {
        case TraceOp::Add: {
            if (ca && va == 0.0) return b;
            if (cb && vb == 0.0) return a;
            if (nodes_[b].op == TraceOp::Neg) return make_binary(TraceOp::Sub, a, nodes_[b].a);
            if (nodes_[a].op == TraceOp::Neg) return make_binary(TraceOp::Sub, b, nodes_[a].a);
            // Pythagorean identity: fa*sin^2(u) + fb*cos^2(u) -> fa when |fa - fb| <= 1e-12 * scale
            // (tight tolerance preserves double-precision accuracy and avoids snapping float32 ULPs).
            {
                constexpr double kPythagTol = 1.0e-12;
                double fa_t = 1.0, fb_t = 1.0;
                uint32_t ta = a, tb = b;
                (void)split_const_mul(a, fa_t, ta);
                (void)split_const_mul(b, fb_t, tb);
                uint32_t u1 = 0, u2 = 0;
                if (((is_trig_square(ta, TraceOp::Sin, u1) && is_trig_square(tb, TraceOp::Cos, u2)) ||
                     (is_trig_square(ta, TraceOp::Cos, u1) && is_trig_square(tb, TraceOp::Sin, u2))) &&
                    u1 == u2) {
                    if (std::fabs(fa_t - 1.0) <= kPythagTol && std::fabs(fb_t - 1.0) <= kPythagTol) {
                        return one_id_;
                    }
                    if ((fa_t > 0.0 && fb_t > 0.0) || (fa_t < 0.0 && fb_t < 0.0)) {
                        const double scale = std::max(std::fabs(fa_t), std::fabs(fb_t));
                        if (std::fabs(fa_t - fb_t) <= kPythagTol * scale) {
                            return make_const(0.5 * (fa_t + fb_t));
                        }
                    }
                }
            }
            if (a == b) {
                return make_binary(TraceOp::Mul, make_const(2.0), a);
            }
            if (nodes_[a].op == TraceOp::Select && nodes_[b].op == TraceOp::Select &&
                nodes_[a].a == nodes_[b].a) {
                const uint32_t ab = nodes_[a].b, ac = nodes_[a].c;
                const uint32_t bb = nodes_[b].b, bc = nodes_[b].c;
                const bool branch_simplifies =
                    (is_const(ab) && is_const(bb)) || (is_const(ac) && is_const(bc)) ||
                    ab == zero_id_ || bb == zero_id_ || ac == zero_id_ || bc == zero_id_;
                if (branch_simplifies) {
                    const uint32_t cond = nodes_[a].a;
                    const uint32_t t = make_binary(TraceOp::Add, ab, bb);
                    const uint32_t f = make_binary(TraceOp::Add, ac, bc);
                    return make_select(cond, t, f);
                }
            }
            if (nodes_[a].op == TraceOp::Mul && nodes_[b].op == TraceOp::Mul) {
                auto is_recip = [&](uint32_t id) -> bool {
                    double num = 0.0;
                    return nodes_[id].op == TraceOp::Div && is_const(nodes_[id].a, &num) && num == 1.0;
                };
                uint32_t ra = UINT32_MAX, ua = 0, rb = UINT32_MAX, ub = 0;
                if (is_recip(nodes_[a].a)) { ra = nodes_[a].a; ua = nodes_[a].b; }
                else if (is_recip(nodes_[a].b)) { ra = nodes_[a].b; ua = nodes_[a].a; }
                if (is_recip(nodes_[b].a)) { rb = nodes_[b].a; ub = nodes_[b].b; }
                else if (is_recip(nodes_[b].b)) { rb = nodes_[b].b; ub = nodes_[b].a; }
                if (ra != UINT32_MAX && ra == rb) {
                    return make_binary(TraceOp::Mul, make_binary(TraceOp::Add, ua, ub), ra);
                }
            }
            double fa = 1.0, fb = 1.0;
            uint32_t xa = a, xb = b;
            const bool sa = split_const_mul(a, fa, xa);
            const bool sb = split_const_mul(b, fb, xb);
            if ((sa || sb) && xa == xb) {
                return make_binary(TraceOp::Mul, make_const(fa + fb), xa);
            }
            if (cb && nodes_[a].op == TraceOp::Add) {
                double c1 = 0.0;
                if (is_const(nodes_[a].a, &c1)) return make_binary(TraceOp::Add, nodes_[a].b, make_const(c1 + vb));
                if (is_const(nodes_[a].b, &c1)) return make_binary(TraceOp::Add, nodes_[a].a, make_const(c1 + vb));
            }
            if (ca && nodes_[b].op == TraceOp::Add) {
                double c1 = 0.0;
                if (is_const(nodes_[b].a, &c1)) return make_binary(TraceOp::Add, nodes_[b].b, make_const(va + c1));
                if (is_const(nodes_[b].b, &c1)) return make_binary(TraceOp::Add, nodes_[b].a, make_const(va + c1));
            }
            if (cb && nodes_[a].op == TraceOp::Sub) {
                double c1 = 0.0;
                if (is_const(nodes_[a].b, &c1)) return make_binary(TraceOp::Add, nodes_[a].a, make_const(vb - c1));
            }
            if (a > b) std::swap(a, b);
            break;
        }
        case TraceOp::Sub: {
            if (cb && vb == 0.0) return a;
            if (ca && va == 0.0) return make_unary(TraceOp::Neg, b);
            if (a == b) return zero_id_;
            if (nodes_[b].op == TraceOp::Neg) return make_binary(TraceOp::Add, a, nodes_[b].a);
            double fa = 1.0, fb = 1.0;
            uint32_t xa = a, xb = b;
            const bool sa = split_const_mul(a, fa, xa);
            const bool sb = split_const_mul(b, fb, xb);
            if ((sa || sb) && xa == xb) {
                return make_binary(TraceOp::Mul, make_const(fa - fb), xa);
            }
            if (cb && nodes_[a].op == TraceOp::Add) {
                double c1 = 0.0;
                if (is_const(nodes_[a].a, &c1)) return make_binary(TraceOp::Add, nodes_[a].b, make_const(c1 - vb));
                if (is_const(nodes_[a].b, &c1)) return make_binary(TraceOp::Add, nodes_[a].a, make_const(c1 - vb));
            }
            if (cb && nodes_[a].op == TraceOp::Sub) {
                double c1 = 0.0;
                if (is_const(nodes_[a].b, &c1)) return make_binary(TraceOp::Sub, nodes_[a].a, make_const(c1 + vb));
            }
            break;
        }
        case TraceOp::Mul: {
            if ((ca && va == 0.0) || (cb && vb == 0.0)) return zero_id_;
            if (ca && va == 1.0) return b;
            if (cb && vb == 1.0) return a;
            if (ca && va == -1.0) return make_unary(TraceOp::Neg, b);
            if (cb && vb == -1.0) return make_unary(TraceOp::Neg, a);
            if (nodes_[a].op == TraceOp::Neg && nodes_[b].op == TraceOp::Neg) {
                return make_binary(TraceOp::Mul, nodes_[a].a, nodes_[b].a);
            }
            if (nodes_[a].op == TraceOp::Neg && cb) {
                return make_binary(TraceOp::Mul, nodes_[a].a, make_const(-vb));
            }
            if (nodes_[b].op == TraceOp::Neg && ca) {
                return make_binary(TraceOp::Mul, make_const(-va), nodes_[b].a);
            }
            if (cb && nodes_[a].op == TraceOp::Mul) {
                double c1 = 0.0;
                uint32_t x = 0;
                if (split_const_mul(a, c1, x)) {
                    return make_binary(TraceOp::Mul, make_const(c1 * vb), x);
                }
            }
            if (ca && nodes_[b].op == TraceOp::Mul) {
                double c2 = 0.0;
                uint32_t x = 0;
                if (split_const_mul(b, c2, x)) {
                    return make_binary(TraceOp::Mul, make_const(va * c2), x);
                }
            }
            if (a == b && nodes_[a].op == TraceOp::Mul) {
                double c1 = 0.0;
                uint32_t x = 0;
                if (split_const_mul(a, c1, x) && !is_const(x) &&
                    std::isfinite(c1) && std::fabs(c1) >= 1.0e-15 && std::fabs(c1) <= 1.0e15) {
                    return make_binary(TraceOp::Mul, make_const(c1 * c1), make_binary(TraceOp::Mul, x, x));
                }
                const uint32_t la = nodes_[a].a;
                const uint32_t lb = nodes_[a].b;
                if (nodes_[la].op == TraceOp::Rsqrt && is_provably_positive(nodes_[la].a)) {
                    return make_binary(TraceOp::Mul, make_binary(TraceOp::Mul, lb, lb),
                                       make_binary(TraceOp::Div, one_id_, nodes_[la].a));
                }
                if (nodes_[lb].op == TraceOp::Rsqrt && is_provably_positive(nodes_[lb].a)) {
                    return make_binary(TraceOp::Mul, make_binary(TraceOp::Mul, la, la),
                                       make_binary(TraceOp::Div, one_id_, nodes_[lb].a));
                }
            }
            if (nodes_[a].op == TraceOp::Select && nodes_[b].op == TraceOp::Select &&
                nodes_[a].a == nodes_[b].a) {
                const uint32_t ab = nodes_[a].b, ac = nodes_[a].c;
                const uint32_t bb = nodes_[b].b, bc = nodes_[b].c;
                const bool branch_simplifies =
                    (is_const(ab) && is_const(bb)) || (is_const(ac) && is_const(bc)) ||
                    ab == zero_id_ || bb == zero_id_ || ac == zero_id_ || bc == zero_id_;
                if (branch_simplifies) {
                    const uint32_t cond = nodes_[a].a;
                    const uint32_t t = make_binary(TraceOp::Mul, ab, bb);
                    const uint32_t f = make_binary(TraceOp::Mul, ac, bc);
                    return make_select(cond, t, f);
                }
            }
            if (a > b) std::swap(a, b);
            break;
        }
        case TraceOp::Div: {
            if (ca && va == 0.0) return zero_id_;
            if (cb && vb == 1.0) return a;
            if (cb && vb == -1.0) return make_unary(TraceOp::Neg, a);
            if (ca && nodes_[b].op == TraceOp::Sqrt) {
                const uint32_t rs = make_unary(TraceOp::Rsqrt, nodes_[b].a);
                return (va == 1.0) ? rs : make_binary(TraceOp::Mul, a, rs);
            }
            if (nodes_[a].op == TraceOp::Rsqrt && nodes_[b].op == TraceOp::Sqrt &&
                nodes_[a].a == nodes_[b].a && is_provably_positive(nodes_[a].a)) {
                return make_binary(TraceOp::Div, one_id_, nodes_[a].a);
            }
            if (cb && std::isfinite(vb) && std::fabs(vb) >= 1.0e-30 && std::fabs(vb) <= 1.0e30) {
                const double inv = 1.0 / vb;
                if (std::isfinite(inv)) {
                    return make_binary(TraceOp::Mul, a, make_const(inv));
                }
            }
            break;
        }
        case TraceOp::Min:
        case TraceOp::Max:
            if (a == b) return a;
            break;
        case TraceOp::And:
            if ((ca && va == 0.0) || (cb && vb == 0.0)) return zero_id_;
            if (ca && va != 0.0) return b;
            if (cb && vb != 0.0) return a;
            if (a == b) return a;
            if (a > b) std::swap(a, b);
            break;
        case TraceOp::Or:
            if ((ca && va != 0.0) || (cb && vb != 0.0)) return one_id_;
            if (ca && va == 0.0) return b;
            if (cb && vb == 0.0) return a;
            if (a == b) return a;
            if (a > b) std::swap(a, b);
            break;
        case TraceOp::CmpEq:
        case TraceOp::CmpNe:
            if (a > b) std::swap(a, b);
            break;
        default:
            break;
    }

    TraceNode node;
    node.op = op;
    node.a = a;
    node.b = b;
    return emit_node(node);
}

uint32_t TraceTape::make_select(uint32_t cond, uint32_t a, uint32_t b) {
    if (a == b) return a;
    double vc = 0.0;
    if (is_const(cond, &vc)) {
        return (vc != 0.0) ? a : b;
    }
    if (nodes_[cond].op == TraceOp::Not) {
        return make_select(nodes_[cond].a, b, a);
    }
    if (nodes_[a].op == TraceOp::Mul && nodes_[cond].op == TraceOp::CmpGt) {
        double eps = 0.0;
        if (is_const(nodes_[cond].b, &eps) && eps > 0.0) {
            const uint32_t u = nodes_[cond].a;
            auto is_inv_guarded_u = [&](uint32_t id) -> bool {
                double num = 0.0;
                if (nodes_[id].op != TraceOp::Div || !is_const(nodes_[id].a, &num) || num != 1.0) return false;
                const uint32_t denom = nodes_[id].b;
                return nodes_[denom].op == TraceOp::Select &&
                       nodes_[denom].a == cond && nodes_[denom].b == u;
            };
            if ((nodes_[a].a == u && is_inv_guarded_u(nodes_[a].b)) ||
                (nodes_[a].b == u && is_inv_guarded_u(nodes_[a].a))) {
                return make_select(cond, one_id_, b);
            }
        }
    }
    TraceNode node;
    node.op = TraceOp::Select;
    node.a = cond;
    node.b = a;
    node.c = b;
    return emit_node(node);
}

std::vector<uint32_t> TraceTape::make_call(
    std::string callee,
    const std::vector<uint32_t>& args,
    uint32_t output_count
) {
    const uint32_t cid = static_cast<uint32_t>(calls_.size());
    calls_.push_back(TraceCall{std::move(callee), args, output_count});
    std::vector<uint32_t> out_ids(output_count);
    for (uint32_t r = 0; r < output_count; ++r) {
        TraceNode node;
        node.op = TraceOp::CallResult;
        node.a = cid;
        node.b = r;
        const uint32_t nid = static_cast<uint32_t>(nodes_.size());
        nodes_.push_back(node);
        out_ids[r] = nid;
    }
    return out_ids;
}

std::vector<uint32_t> TraceTape::make_loop(
    std::string name,
    uint32_t iter_count,
    const std::vector<uint32_t>& init_state,
    const std::vector<uint32_t>& invariant_inputs,
    TraceTape body,
    uint32_t trip_count_input_slot,
    uint32_t trip_count_input_index
) {
    body.compact_dce();
    const uint32_t lid = static_cast<uint32_t>(loops_.size());
    TraceLoop lp;
    lp.name = std::move(name);
    lp.iter_count = iter_count;
    lp.trip_count_input_slot = trip_count_input_slot;
    lp.trip_count_input_index = trip_count_input_index;
    lp.init_state = init_state;
    lp.invariant_inputs = invariant_inputs;
    lp.body = std::make_unique<TraceTape>(std::move(body));
    loops_.push_back(std::move(lp));

    std::vector<uint32_t> out_ids(init_state.size());
    for (size_t k = 0; k < init_state.size(); ++k) {
        TraceNode node;
        node.op = TraceOp::LoopResult;
        node.a = lid;
        node.b = static_cast<uint32_t>(k);
        const uint32_t nid = static_cast<uint32_t>(nodes_.size());
        nodes_.push_back(node);
        out_ids[k] = nid;
    }
    return out_ids;
}

void TraceTape::compact_dce() {
    const size_t n_old = nodes_.size();

    // Filter out invalid outputs (`node_id >= n_old`) and shadowed duplicate `(slot, index)`
    // entries BEFORE liveness marking so overwritten outputs do not keep dead subgraphs alive.
    {
        std::unordered_map<uint64_t, size_t> last_valid;
        last_valid.reserve(outputs_.size());
        for (size_t oi = 0; oi < outputs_.size(); ++oi) {
            if (outputs_[oi].node_id >= n_old) continue;
            const uint64_t key = (static_cast<uint64_t>(outputs_[oi].slot) << 32) |
                                 static_cast<uint64_t>(outputs_[oi].index);
            last_valid[key] = oi;
        }
        std::vector<TraceOutput> filtered;
        filtered.reserve(last_valid.size());
        for (size_t oi = 0; oi < outputs_.size(); ++oi) {
            if (outputs_[oi].node_id >= n_old) continue;
            const uint64_t key = (static_cast<uint64_t>(outputs_[oi].slot) << 32) |
                                 static_cast<uint64_t>(outputs_[oi].index);
            if (last_valid[key] == oi) {
                filtered.push_back(outputs_[oi]);
            }
        }
        outputs_.swap(filtered);
    }

    std::vector<uint8_t> live(n_old, 0);
    std::vector<uint8_t> call_live(calls_.size(), 0);
    std::vector<uint8_t> loop_live(loops_.size(), 0);

    for (const auto& out : outputs_) {
        if (out.node_id < n_old) live[out.node_id] = 1;
    }
    for (size_t i = n_old; i > 0; --i) {
        const size_t idx = i - 1;
        if (!live[idx]) continue;
        const TraceNode& n = nodes_[idx];
        if (n.op == TraceOp::CallResult) {
            if (n.a < calls_.size() && !call_live[n.a]) {
                call_live[n.a] = 1;
                for (uint32_t arg : calls_[n.a].args) {
                    if (arg < n_old) live[arg] = 1;
                }
            }
            continue;
        }
        if (n.op == TraceOp::LoopResult) {
            if (n.a < loops_.size() && !loop_live[n.a]) {
                loop_live[n.a] = 1;
                for (uint32_t s : loops_[n.a].init_state) {
                    if (s < n_old) live[s] = 1;
                }
                for (uint32_t inv : loops_[n.a].invariant_inputs) {
                    if (inv < n_old) live[inv] = 1;
                }
            }
            continue;
        }
        const int arity = op_arity(n.op);
        if (arity >= 1 && n.a < n_old) live[n.a] = 1;
        if (arity >= 2 && n.b < n_old) live[n.b] = 1;
        if (arity >= 3 && n.c < n_old) live[n.c] = 1;
    }

    // Compact live calls & loops first so CallResult/LoopResult IDs remap cleanly.
    std::vector<uint32_t> call_remap(calls_.size(), UINT32_MAX);
    std::vector<TraceCall> new_calls;
    for (size_t c = 0; c < calls_.size(); ++c) {
        if (!call_live[c]) continue;
        call_remap[c] = static_cast<uint32_t>(new_calls.size());
        new_calls.push_back(std::move(calls_[c]));
    }
    std::vector<uint32_t> loop_remap(loops_.size(), UINT32_MAX);
    std::vector<TraceLoop> new_loops;
    for (size_t l = 0; l < loops_.size(); ++l) {
        if (!loop_live[l]) continue;
        loop_remap[l] = static_cast<uint32_t>(new_loops.size());
        if (loops_[l].body) loops_[l].body->compact_dce();
        new_loops.push_back(std::move(loops_[l]));
    }

    std::vector<uint32_t> remap(n_old, 0);
    std::vector<TraceNode> compacted;
    compacted.reserve(n_old);
    for (size_t i = 0; i < n_old; ++i) {
        if (!live[i]) continue;
        const uint32_t new_id = static_cast<uint32_t>(compacted.size());
        remap[i] = new_id;
        TraceNode node = nodes_[i];
        if (node.op == TraceOp::CallResult) {
            if (node.a < call_remap.size() && call_remap[node.a] != UINT32_MAX) {
                node.a = call_remap[node.a];
            } else {
                node = TraceNode{};
                node.op = TraceOp::Const;
                node.imm = 0.0;
            }
        } else if (node.op == TraceOp::LoopResult) {
            if (node.a < loop_remap.size() && loop_remap[node.a] != UINT32_MAX) {
                node.a = loop_remap[node.a];
            } else {
                node = TraceNode{};
                node.op = TraceOp::Const;
                node.imm = 0.0;
            }
        } else {
            const int arity = op_arity(node.op);
            if (arity >= 1) node.a = (node.a < n_old) ? remap[node.a] : 0u;
            if (arity >= 2) node.b = (node.b < n_old) ? remap[node.b] : 0u;
            if (arity >= 3) node.c = (node.c < n_old) ? remap[node.c] : 0u;
        }
        compacted.push_back(node);
    }

    for (auto& call : new_calls) {
        for (uint32_t& arg : call.args) arg = (arg < n_old) ? remap[arg] : 0u;
    }
    for (auto& lp : new_loops) {
        for (uint32_t& s : lp.init_state) s = (s < n_old) ? remap[s] : 0u;
        for (uint32_t& inv : lp.invariant_inputs) inv = (inv < n_old) ? remap[inv] : 0u;
    }
    for (auto& out : outputs_) {
        out.node_id = (out.node_id < remap.size()) ? remap[out.node_id] : 0u;
    }

    nodes_.swap(compacted);
    calls_.swap(new_calls);
    loops_.swap(new_loops);
    const_map_.clear();
    cse_map_.clear();
    bool has_zero = false;
    bool has_one = false;
    zero_id_ = 0;
    one_id_ = 0;
    for (uint32_t i = 0; i < static_cast<uint32_t>(nodes_.size()); ++i) {
        const TraceNode& n = nodes_[i];
        if (n.op == TraceOp::Const) {
            double v = (n.imm == 0.0) ? 0.0 : n.imm;
            uint64_t bits = 0;
            std::memcpy(&bits, &v, sizeof(bits));
            const_map_.emplace(bits, i);
            if (v == 0.0) {
                zero_id_ = i;
                has_zero = true;
            }
            if (v == 1.0) {
                one_id_ = i;
                has_one = true;
            }
        } else if (n.op != TraceOp::CallResult && n.op != TraceOp::LoopResult) {
            cse_map_.emplace(ExprKey{static_cast<uint8_t>(n.op), n.a, n.b, n.c}, i);
        }
    }
    if (!has_zero) zero_id_ = make_const(0.0);
    if (!has_one) one_id_ = make_const(1.0);
}

void TraceTape::evaluate(
    const float* const* inputs, float* const* outputs, const TraceCallHandler& call_handler
) const {
    evaluate_tape_impl<float>(*this, inputs, outputs, call_handler);
}

void TraceTape::evaluate(
    const double* const* inputs, double* const* outputs, const TraceCallHandler& call_handler
) const {
    evaluate_tape_impl<double>(*this, inputs, outputs, call_handler);
}

}  // namespace steel_ref
