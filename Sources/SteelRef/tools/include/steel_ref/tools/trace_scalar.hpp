// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "steel_ref/math/scalar.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace steel_ref {

class TraceTape;

/// SSA operation kinds recorded by `TraceTape` when running Steel dynamics
/// kernels with `Scalar = TraceScalar` (symbolic expression tracing).
enum class TraceOp : uint8_t {
    Const = 0,
    Input = 1,
    Add = 2,
    Sub = 3,
    Mul = 4,
    Div = 5,
    Neg = 6,
    Sqrt = 7,
    Abs = 8,
    Sin = 9,
    Cos = 10,
    Atan2 = 11,
    Exp = 12,
    Expm1 = 13,
    Log = 14,
    Log1p = 15,
    Pow = 16,
    Floor = 17,
    Ceil = 18,
    Min = 19,
    Max = 20,
    CmpLt = 21,
    CmpLe = 22,
    CmpGt = 23,
    CmpGe = 24,
    CmpEq = 25,
    CmpNe = 26,
    And = 27,
    Or = 28,
    Not = 29,
    Select = 30,
    /// Hardware reciprocal square root: `1 / sqrt(a)`.
    Rsqrt = 31,
    /// Output `b` of opaque primitive call `calls_[a]`.
    CallResult = 32,
    /// Loop-carried state element `b` produced by structured loop `loops_[a]`.
    LoopResult = 33,
};

struct TraceNode {
    TraceOp op = TraceOp::Const;
    uint32_t a = 0;
    uint32_t b = 0;
    uint32_t c = 0;
    double imm = 0.0;
    uint32_t input_slot = 0;
    uint32_t input_index = 0;
};

struct TraceSlot {
    std::string name;
    uint32_t size = 0;
};

struct TraceOutput {
    uint32_t slot = 0;
    uint32_t index = 0;
    uint32_t node_id = 0;
};

/// Opaque multi-input, multi-output primitive call inside a `TraceTape`
/// (e.g., `svd3`, `eig3`, analytic contact query, or specialized small-hull SAT).
struct TraceCall {
    std::string callee;
    std::vector<uint32_t> args;
    uint32_t output_count = 0;
};

/// Structured loop region inside a `TraceTape`.
/// `body` traces a single iteration with:
///   - input slot 0 ("state"):     loop-carried state of size `init_state.size()`
///   - input slot 1 ("invariant"): loop-invariant parent values of size `invariant_inputs.size()`
///   - output slot 0 ("state_next"): updated loop-carried state of size `init_state.size()`
struct TraceLoop {
    std::string name;
    uint32_t iter_count = 0;
    /// Optional runtime trip count (if != UINT32_MAX, read from parent input[slot][index]).
    uint32_t trip_count_input_slot = UINT32_MAX;
    uint32_t trip_count_input_index = 0;
    std::vector<uint32_t> init_state;
    std::vector<uint32_t> invariant_inputs;
    std::unique_ptr<TraceTape> body;

    TraceLoop() = default;
    TraceLoop(TraceLoop&&) noexcept = default;
    TraceLoop& operator=(TraceLoop&&) noexcept = default;
    TraceLoop(const TraceLoop& other);
    TraceLoop& operator=(const TraceLoop& other);
};

/// Callback for concrete CPU evaluation of opaque `TraceCall` primitives.
using TraceCallHandler = std::function<void(
    const std::string& callee,
    const double* args,
    size_t arg_count,
    double* outputs,
    size_t output_count
)>;

/// Summary statistics for a `TraceTape`, including live-range register pressure estimates.
struct TraceTapeStats {
    size_t total_nodes = 0;
    size_t arith_nodes = 0;
    size_t trans_nodes = 0;
    size_t select_nodes = 0;
    size_t input_nodes = 0;
    size_t const_nodes = 0;
    size_t output_count = 0;
    size_t loop_count = 0;
    size_t call_count = 0;
    size_t loop_body_nodes = 0;
    size_t peak_live_values = 0;
    size_t scheduled_peak_live_values = 0;
};

/// Append-only structured SSA expression DAG with on-the-fly constant folding,
/// algebraic/trig identity pruning, `rsqrt` lowering, structured `TraceLoop`
/// regions, opaque `TraceCall` primitives, CSE, DCE, live-range scheduling,
/// and direct float/double evaluation.
class TraceTape {
public:
    TraceTape() {
        // Reserve canonical constants 0.0 and 1.0 at IDs 0 and 1.
        zero_id_ = make_const(0.0);
        one_id_ = make_const(1.0);
    }

    uint32_t zero_id() const noexcept { return zero_id_; }
    uint32_t one_id() const noexcept { return one_id_; }

    uint32_t add_input_slot(std::string name, uint32_t size) {
        uint32_t slot = static_cast<uint32_t>(input_slots_.size());
        input_slots_.push_back({std::move(name), size});
        return slot;
    }

    uint32_t add_output_slot(std::string name, uint32_t size) {
        uint32_t slot = static_cast<uint32_t>(output_slots_.size());
        output_slots_.push_back({std::move(name), size});
        return slot;
    }

    uint32_t make_const(double v);
    uint32_t make_input(uint32_t slot, uint32_t index);
    uint32_t make_unary(TraceOp op, uint32_t a);
    uint32_t make_binary(TraceOp op, uint32_t a, uint32_t b);
    uint32_t make_select(uint32_t cond, uint32_t a, uint32_t b);

    /// Record an opaque multi-output primitive call and return the SSA node IDs
    /// for its `output_count` outputs.
    std::vector<uint32_t> make_call(
        std::string callee,
        const std::vector<uint32_t>& args,
        uint32_t output_count
    );

    /// Record a structured loop region (`iter_count` iterations of `body` over
    /// `init_state` with read-only `invariant_inputs`) and return the final
    /// state SSA node IDs.
    std::vector<uint32_t> make_loop(
        std::string name,
        uint32_t iter_count,
        const std::vector<uint32_t>& init_state,
        const std::vector<uint32_t>& invariant_inputs,
        TraceTape body,
        uint32_t trip_count_input_slot = UINT32_MAX,
        uint32_t trip_count_input_index = 0
    );

    void record_output(uint32_t slot, uint32_t index, uint32_t node_id) {
        outputs_.push_back({slot, index, node_id});
    }

    /// Eliminate nodes, calls, and loops unreachable from recorded outputs and compact IDs.
    void compact_dce();

    /// Concrete evaluation of the tape for verification against `float` / `double` reference.
    void evaluate(
        const float* const* inputs,
        float* const* outputs,
        const TraceCallHandler& call_handler = {}
    ) const;
    void evaluate(
        const double* const* inputs,
        double* const* outputs,
        const TraceCallHandler& call_handler = {}
    ) const;

    const std::vector<TraceNode>& nodes() const noexcept { return nodes_; }
    const std::vector<TraceSlot>& input_slots() const noexcept { return input_slots_; }
    const std::vector<TraceSlot>& output_slots() const noexcept { return output_slots_; }
    const std::vector<TraceOutput>& outputs() const noexcept { return outputs_; }
    const std::vector<TraceCall>& calls() const noexcept { return calls_; }
    const std::vector<TraceLoop>& loops() const noexcept { return loops_; }

    static TraceTape*& active_slot() noexcept {
        thread_local TraceTape* current = nullptr;
        return current;
    }

    static TraceTape& active() noexcept { return *active_slot(); }

    struct Scope {
        TraceTape* prev = nullptr;
        explicit Scope(TraceTape& tape) noexcept : prev(TraceTape::active_slot()) {
            TraceTape::active_slot() = &tape;
        }
        ~Scope() noexcept { TraceTape::active_slot() = prev; }
        Scope(const Scope&) = delete;
        Scope& operator=(const Scope&) = delete;
    };

private:
    struct ExprKey {
        uint8_t op;
        uint32_t a;
        uint32_t b;
        uint32_t c;
        bool operator==(const ExprKey& o) const noexcept {
            return op == o.op && a == o.a && b == o.b && c == o.c;
        }
    };
    struct ExprKeyHash {
        size_t operator()(const ExprKey& k) const noexcept {
            uint64_t h = static_cast<uint64_t>(k.op) * 0x9e3779b97f4a7c15ULL;
            h ^= static_cast<uint64_t>(k.a) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            h ^= static_cast<uint64_t>(k.b) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            h ^= static_cast<uint64_t>(k.c) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            return static_cast<size_t>(h);
        }
    };

    bool is_const(uint32_t id, double* out = nullptr) const noexcept {
        const auto& n = nodes_[id];
        if (n.op != TraceOp::Const) return false;
        if (out) *out = n.imm;
        return true;
    }

    /// Extract `(coeff, inner_id)` if `id` is `const * inner` or `inner * const` or `-inner`.
    bool split_const_mul(uint32_t id, double& coeff, uint32_t& inner) const noexcept;
    /// True if `id` is `trig_op(arg)^2` (allowing sign negation inside the square).
    bool is_trig_square(uint32_t id, TraceOp trig_op, uint32_t& arg_out) const noexcept;
    /// True if `id` is provably strictly positive (> 0) for all non-NaN inputs.
    bool is_provably_positive(uint32_t id, int depth = 0) const noexcept;
    /// True if `id` is provably non-negative (>= 0) for all non-NaN inputs.
    bool is_provably_nonneg(uint32_t id, int depth = 0) const noexcept;

    uint32_t emit_node(const TraceNode& node);

    std::vector<TraceNode> nodes_;
    std::vector<TraceSlot> input_slots_;
    std::vector<TraceSlot> output_slots_;
    std::vector<TraceOutput> outputs_;
    std::vector<TraceCall> calls_;
    std::vector<TraceLoop> loops_;
    std::unordered_map<uint64_t, uint32_t> const_map_;
    std::unordered_map<ExprKey, uint32_t, ExprKeyHash> cse_map_;
    uint32_t zero_id_ = 0;
    uint32_t one_id_ = 1;
};

inline TraceLoop::TraceLoop(const TraceLoop& other)
    : name(other.name),
      iter_count(other.iter_count),
      trip_count_input_slot(other.trip_count_input_slot),
      trip_count_input_index(other.trip_count_input_index),
      init_state(other.init_state),
      invariant_inputs(other.invariant_inputs),
      body(other.body ? std::make_unique<TraceTape>(*other.body) : nullptr) {}

inline TraceLoop& TraceLoop::operator=(const TraceLoop& other) {
    if (this == &other) return *this;
    name = other.name;
    iter_count = other.iter_count;
    trip_count_input_slot = other.trip_count_input_slot;
    trip_count_input_index = other.trip_count_input_index;
    init_state = other.init_state;
    invariant_inputs = other.invariant_inputs;
    body = other.body ? std::make_unique<TraceTape>(*other.body) : nullptr;
    return *this;
}

/// Compute a live-range-minimizing valid topological node order for `tape`.
std::vector<uint32_t> compute_live_range_schedule(const TraceTape& tape);

/// Estimate peak simultaneously live non-constant SSA values under `order`
/// (or natural trace order when `order == nullptr`).
size_t estimate_peak_live_values(
    const TraceTape& tape,
    const std::vector<uint32_t>* order = nullptr
);

/// Compute summary statistics (node breakdown + unscheduled vs scheduled peak live values).
TraceTapeStats compute_tape_stats(const TraceTape& tape);

// ── TraceBool & TraceScalar ────────────────────────────────────────────────

struct TraceBool {
    uint32_t id = 0;

    TraceBool() : id(TraceTape::active().zero_id()) {}
    explicit TraceBool(uint32_t node_id) noexcept : id(node_id) {}
    TraceBool(bool v) : id(v ? TraceTape::active().one_id() : TraceTape::active().zero_id()) {}

    TraceBool operator!() const {
        return TraceBool(TraceTape::active().make_unary(TraceOp::Not, id));
    }
    TraceBool operator&&(const TraceBool& o) const {
        return TraceBool(TraceTape::active().make_binary(TraceOp::And, id, o.id));
    }
    TraceBool operator||(const TraceBool& o) const {
        return TraceBool(TraceTape::active().make_binary(TraceOp::Or, id, o.id));
    }
};

struct TraceScalar {
    uint32_t id = 0;

    TraceScalar() : id(TraceTape::active().zero_id()) {}
    explicit TraceScalar(uint32_t node_id, int /*tag*/) noexcept : id(node_id) {}
    TraceScalar(float v) : id(TraceTape::active().make_const(static_cast<double>(v))) {}
    TraceScalar(double v) : id(TraceTape::active().make_const(v)) {}
    TraceScalar(int v) : id(TraceTape::active().make_const(static_cast<double>(v))) {}

    static TraceScalar from_node(uint32_t node_id) noexcept { return TraceScalar(node_id, 0); }
    static TraceScalar input(uint32_t slot, uint32_t index) {
        return from_node(TraceTape::active().make_input(slot, index));
    }

    TraceScalar operator-() const {
        return from_node(TraceTape::active().make_unary(TraceOp::Neg, id));
    }
    TraceScalar operator+(const TraceScalar& o) const {
        return from_node(TraceTape::active().make_binary(TraceOp::Add, id, o.id));
    }
    TraceScalar operator-(const TraceScalar& o) const {
        return from_node(TraceTape::active().make_binary(TraceOp::Sub, id, o.id));
    }
    TraceScalar operator*(const TraceScalar& o) const {
        return from_node(TraceTape::active().make_binary(TraceOp::Mul, id, o.id));
    }
    TraceScalar operator/(const TraceScalar& o) const {
        return from_node(TraceTape::active().make_binary(TraceOp::Div, id, o.id));
    }

    TraceScalar& operator+=(const TraceScalar& o) { *this = *this + o; return *this; }
    TraceScalar& operator-=(const TraceScalar& o) { *this = *this - o; return *this; }
    TraceScalar& operator*=(const TraceScalar& o) { *this = *this * o; return *this; }
    TraceScalar& operator/=(const TraceScalar& o) { *this = *this / o; return *this; }
};

inline TraceScalar operator+(float a, const TraceScalar& b) { return TraceScalar(a) + b; }
inline TraceScalar operator-(float a, const TraceScalar& b) { return TraceScalar(a) - b; }
inline TraceScalar operator*(float a, const TraceScalar& b) { return TraceScalar(a) * b; }
inline TraceScalar operator/(float a, const TraceScalar& b) { return TraceScalar(a) / b; }
inline TraceScalar operator+(double a, const TraceScalar& b) { return TraceScalar(a) + b; }
inline TraceScalar operator-(double a, const TraceScalar& b) { return TraceScalar(a) - b; }
inline TraceScalar operator*(double a, const TraceScalar& b) { return TraceScalar(a) * b; }
inline TraceScalar operator/(double a, const TraceScalar& b) { return TraceScalar(a) / b; }

template <>
struct ScalarTraits<TraceScalar> {
    static constexpr bool is_traced = true;
    using Bool = TraceBool;
};

template <>
struct ScalarOps<TraceScalar> {
    static constexpr bool is_traced = true;
    using Bool = TraceBool;

    static inline TraceScalar zero() { return TraceScalar::from_node(TraceTape::active().zero_id()); }
    static inline TraceScalar one() { return TraceScalar::from_node(TraceTape::active().one_id()); }
    static inline TraceScalar constant(double v) {
        return TraceScalar::from_node(TraceTape::active().make_const(v));
    }

    static inline TraceScalar abs(const TraceScalar& x) {
        return TraceScalar::from_node(TraceTape::active().make_unary(TraceOp::Abs, x.id));
    }
    static inline TraceScalar sqrt(const TraceScalar& x) {
        return TraceScalar::from_node(TraceTape::active().make_unary(TraceOp::Sqrt, x.id));
    }
    static inline TraceScalar sin(const TraceScalar& x) {
        return TraceScalar::from_node(TraceTape::active().make_unary(TraceOp::Sin, x.id));
    }
    static inline TraceScalar cos(const TraceScalar& x) {
        return TraceScalar::from_node(TraceTape::active().make_unary(TraceOp::Cos, x.id));
    }
    static inline TraceScalar atan2(const TraceScalar& y, const TraceScalar& x) {
        return TraceScalar::from_node(TraceTape::active().make_binary(TraceOp::Atan2, y.id, x.id));
    }
    static inline TraceScalar exp(const TraceScalar& x) {
        return TraceScalar::from_node(TraceTape::active().make_unary(TraceOp::Exp, x.id));
    }
    static inline TraceScalar expm1(const TraceScalar& x) {
        return TraceScalar::from_node(TraceTape::active().make_unary(TraceOp::Expm1, x.id));
    }
    static inline TraceScalar log(const TraceScalar& x) {
        return TraceScalar::from_node(TraceTape::active().make_unary(TraceOp::Log, x.id));
    }
    static inline TraceScalar log1p(const TraceScalar& x) {
        return TraceScalar::from_node(TraceTape::active().make_unary(TraceOp::Log1p, x.id));
    }
    static inline TraceScalar pow(const TraceScalar& a, const TraceScalar& b) {
        return TraceScalar::from_node(TraceTape::active().make_binary(TraceOp::Pow, a.id, b.id));
    }
    static inline TraceScalar floor(const TraceScalar& x) {
        return TraceScalar::from_node(TraceTape::active().make_unary(TraceOp::Floor, x.id));
    }
    static inline TraceScalar ceil(const TraceScalar& x) {
        return TraceScalar::from_node(TraceTape::active().make_unary(TraceOp::Ceil, x.id));
    }
    static inline TraceScalar hypot(const TraceScalar& a, const TraceScalar& b) {
        return sqrt(a * a + b * b);
    }
    static inline TraceScalar min(const TraceScalar& a, const TraceScalar& b) {
        return TraceScalar::from_node(TraceTape::active().make_binary(TraceOp::Min, a.id, b.id));
    }
    static inline TraceScalar max(const TraceScalar& a, const TraceScalar& b) {
        return TraceScalar::from_node(TraceTape::active().make_binary(TraceOp::Max, a.id, b.id));
    }
    static inline TraceScalar select(const TraceBool& c, const TraceScalar& a, const TraceScalar& b) {
        return TraceScalar::from_node(TraceTape::active().make_select(c.id, a.id, b.id));
    }

    static inline TraceBool lt(const TraceScalar& a, const TraceScalar& b) {
        return TraceBool(TraceTape::active().make_binary(TraceOp::CmpLt, a.id, b.id));
    }
    static inline TraceBool le(const TraceScalar& a, const TraceScalar& b) {
        return TraceBool(TraceTape::active().make_binary(TraceOp::CmpLe, a.id, b.id));
    }
    static inline TraceBool gt(const TraceScalar& a, const TraceScalar& b) {
        return TraceBool(TraceTape::active().make_binary(TraceOp::CmpGt, a.id, b.id));
    }
    static inline TraceBool ge(const TraceScalar& a, const TraceScalar& b) {
        return TraceBool(TraceTape::active().make_binary(TraceOp::CmpGe, a.id, b.id));
    }
    static inline TraceBool eq(const TraceScalar& a, const TraceScalar& b) {
        return TraceBool(TraceTape::active().make_binary(TraceOp::CmpEq, a.id, b.id));
    }
    static inline TraceBool ne(const TraceScalar& a, const TraceScalar& b) {
        return TraceBool(TraceTape::active().make_binary(TraceOp::CmpNe, a.id, b.id));
    }
    static inline bool is_finite(const TraceScalar&) noexcept { return true; }
};

}  // namespace steel_ref
