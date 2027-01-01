// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

// Default initializers for the C ABI structs. Everything else is implemented in
// Swift (Sources/SteelC/Swift) with @_cdecl.
#include "steel.h"

#include <math.h>
#include <string.h>

void steel_link_desc_init(steel_link_desc* desc) {
    if (!desc)
        return;
    memset(desc, 0, sizeof *desc);
    desc->struct_size = (uint32_t)sizeof *desc;
    for (size_t i = 0; i < 6; ++i) {
        desc->d6_axes[i].effort_limit = INFINITY;
        desc->d6_axes[i].velocity_limit = INFINITY;
        desc->d6_axes[i].lower = -INFINITY;
        desc->d6_axes[i].upper = INFINITY;
    }
    desc->joint_type = STEEL_JOINT_REVOLUTE;
    desc->parent = -1;
    desc->parent_anchor.rotation[3] = 1.0f;
    desc->child_anchor.rotation[3] = 1.0f;
    desc->axis[2] = 1.0f;
    desc->angular_damping = -1.0f;
    desc->mass = 1.0f;
    desc->inertia[0] = desc->inertia[1] = desc->inertia[2] = 1.0f;
    desc->gravity_scale = 1.0f;
    desc->effort_limit = INFINITY;
    desc->limit_lower = -INFINITY;
    desc->limit_upper = INFINITY;
    desc->velocity_limit = INFINITY;
    desc->shape_type = STEEL_SHAPE_NONE;
    desc->friction = 0.8f;
    desc->restitution = 0.0f;
    desc->gap = NAN;
    desc->cable_rest_rotation[3] = 1.0f;
}

void steel_sim_desc_init(steel_sim_desc* desc) {
    if (!desc)
        return;
    memset(desc, 0, sizeof *desc);
    desc->struct_size = (uint32_t)sizeof *desc;
    desc->worlds = 1;
    desc->dt = 1.0f / 240.0f;
    desc->iterations = 12;
    desc->velocity_iterations = 0;
    desc->max_rows_per_world = 0;          /* 0 = auto-size from model */
    desc->max_contact_pairs_per_world = 0; /* 0 = auto-size from model */
    desc->solve_mode = STEEL_SOLVE_SERIAL;
    desc->contact_response = STEEL_RESPONSE_AUTO;
    desc->options_preset = STEEL_PRESET_DEFAULT;
    desc->failure_policy = STEEL_FAILURE_STRICT;
    desc->contacts = STEEL_CONTACTS_AUTO;
    desc->nesterov = -1;
    desc->sleeping = -1;
    desc->sleep_linear_speed = NAN;
    desc->sleep_angular_speed = NAN;
    desc->sleep_quiet_time = NAN;
    desc->contact_hertz = NAN;
    desc->contact_damping_ratio = NAN;
    desc->contact_warmstart = -1;
    desc->contact_warmstart_decay = NAN;
    desc->contact_compliance = -1;
    desc->contact_gap_gate = NAN;
    desc->joint_limit_activation_gap = NAN;
    desc->fuse_joint_velocity_limits = -1;
    desc->update_mass_matrix_interval = -1;
    desc->body_pair_reduction = -1;
    desc->body_pair_cell_size = NAN;
    desc->speculative_contact_gap_max = NAN;
    desc->mass_matrix_relative_load = NAN;
    desc->pinch_blocks = -1;
    desc->backend = STEEL_BACKEND_AUTO;
}

void steel_shape_desc_init(steel_shape_desc* desc) {
    if (!desc)
        return;
    memset(desc, 0, sizeof *desc);
    desc->struct_size = (uint32_t)sizeof *desc;
    desc->type = STEEL_SHAPE_SPHERE;
    desc->size[0] = 0.05f;
    desc->pose.rotation[3] = 1.0f;
    desc->friction = 0.8f;
    desc->restitution = 0.0f;
    desc->gap = NAN;
}

void steel_ground_desc_init(steel_ground_desc* desc) {
    if (!desc)
        return;
    memset(desc, 0, sizeof *desc);
    desc->struct_size = (uint32_t)sizeof *desc;
    desc->enabled = 1;
    desc->friction = 0.8f;
    desc->restitution = 0.0f;
    desc->gap = NAN;
}

void steel_load_options_init(steel_load_options* options) {
    if (!options)
        return;
    memset(options, 0, sizeof *options);
    options->struct_size = (uint32_t)sizeof *options;
    options->scale = 1.0f;
    options->lenient = 0;
}

void steel_compile_options_init(steel_compile_options* options) {
    if (!options)
        return;
    memset(options, 0, sizeof *options);
    options->struct_size = (uint32_t)sizeof *options;
    options->mode = STEEL_COMPILE_MODE_AUTO;
    options->verify = 1;
    options->verify_tolerance = 2e-3f;
    options->verify_steps = 2;
    options->allow_fallback = 1;
    options->loop_rolled_pgs = 1;
    options->schedule_live_range = 1;
    options->cache_dir = NULL;
}
