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
    desc->max_rows_per_world = 64;
    desc->max_contact_pairs_per_world = 16;
    desc->contact_response = STEEL_RESPONSE_AUTO;
    desc->options_preset = STEEL_PRESET_DEFAULT;
    desc->failure_policy = STEEL_FAILURE_STRICT;
    desc->contacts = STEEL_CONTACTS_AUTO;
    desc->nesterov = -1;
    desc->propagation_same_articulation_rows = -1;
    desc->bilateral_preelimination = -1;
    desc->bilateral_include_mimics = -1;
    desc->sleeping = -1;
    desc->contact_regularization = -1.0f;
    desc->sleep_linear_speed = -1.0f;
    desc->sleep_angular_speed = -1.0f;
    desc->sleep_quiet_time = -1.0f;
}

void steel_solver_overrides_init(steel_solver_overrides* options) {
    if (!options) return;
    *options = (steel_solver_overrides){
        .struct_size = sizeof *options, .contact_warmstart = -1, .contact_warmstart_decay = -1,
        .friction_anchor_beta = -1, .contact_friction_position_iterations = -2, .contact_friction_gap_max = NAN,
        .contact_compliance = -1, .row_schedule = -1, .propagation_color_order = -1,
        .sleep_skip_constraints = -1, .contact_gap_gate = NAN, .joint_limit_activation_gap = NAN, .fuse_joint_velocity_limits = -1,
        .free_rigid_torsional_friction = NAN, .free_rigid_rolling_friction = NAN,
        .update_mass_matrix_interval = -1, .deterministic = -1,
        .body_pair_reduction = -1, .reduce_heightfield_contacts = -1, .body_pair_cell_size = NAN,
        .speculative_contact_gap_max = NAN, .contact_matching = -1, .contact_matching_body_frame = -1, .contact_matching_pos_threshold = NAN, .contact_matching_normal_dot_threshold = NAN,
    };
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
}

void steel_load_options_init(steel_load_options* options) {
    if (!options)
        return;
    memset(options, 0, sizeof *options);
    options->struct_size = (uint32_t)sizeof *options;
    options->scale = 1.0f;
    options->lenient = 0;
}
