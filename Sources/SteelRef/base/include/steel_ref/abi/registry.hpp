// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "steel_ref_base.h"

#include <memory>

namespace steel_ref {

/// Layer-agnostic host container for optional specialization hooks & differential verifiers.
///
/// Each layer (`collision`, `solver`, and optional `tools`) attaches its own typed hook table
/// into dedicated opaque slots without introducing upward or cross-layer dependencies into `base`.
struct Registry {
    std::shared_ptr<void> collision_hooks;
    std::shared_ptr<void> collision_c_state;
    std::shared_ptr<void> solver_hooks;
    std::shared_ptr<void> solver_c_state;
};

}  // namespace steel_ref

struct steel_ref_registry {
    steel_ref::Registry reg;
};
