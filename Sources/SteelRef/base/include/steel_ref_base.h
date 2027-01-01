/* SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors */
/* SPDX-License-Identifier: Apache-2.0 */

#ifndef STEEL_REF_BASE_H
#define STEEL_REF_BASE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ── Shared Opaque Handles ──────────────────────────────────────────────── */

/* Unified specialization & differential-verification registry shared across
 * collision, solver, and optional SteelRefTools. */
typedef struct steel_ref_registry steel_ref_registry;

/* ── Unified Status & Typed Error ───────────────────────────────────────── */

typedef enum steel_ref_status {
    STEEL_REF_OK = 0,
    STEEL_REF_INVALID_ARGUMENT = 1,
    STEEL_REF_UNSUPPORTED = 2,
    STEEL_REF_CAPACITY_EXCEEDED = 3,
    STEEL_REF_NON_FINITE_STATE = 4,
    STEEL_REF_INTERNAL_ERROR = 5,
    /* Collision-layer diagnostics */
    STEEL_REF_INVALID_LAYOUT = 10,
    STEEL_REF_CROSS_WORLD_PAIR = 11,
    STEEL_REF_INVALID_GEOMETRY = 12,
    STEEL_REF_INVALID_POSE = 13,
    STEEL_REF_MISSING_BODY_POSE = 14,
    STEEL_REF_DUPLICATE_BODY_POSE = 15,
    STEEL_REF_INVALID_CONTACT_NORMAL = 16,
    STEEL_REF_CONVEX_QUERY_FAILED = 17,
    STEEL_REF_INVALID_TIME_STEP = 18
} steel_ref_status;

#define STEEL_REF_ERROR_MESSAGE_CAPACITY 512

typedef struct steel_ref_error {
    int32_t code; /* steel_ref_status */
    char message[STEEL_REF_ERROR_MESSAGE_CAPACITY];
} steel_ref_error;

void steel_ref_error_clear(steel_ref_error* err);

/* ── Material Combination Modes ─────────────────────────────────────────── */

/* Exact Scene.swift FrictionCombineMode raw values. */
typedef enum steel_ref_friction_combine {
    STEEL_REF_FRICTION_GEOMETRIC_MEAN = 0,
    STEEL_REF_FRICTION_MULTIPLY = 1,
    STEEL_REF_FRICTION_MINIMUM = 2,
    STEEL_REF_FRICTION_MAXIMUM = 3,
    STEEL_REF_FRICTION_AVERAGE = 4
} steel_ref_friction_combine;

/* Exact Scene.swift RestitutionCombineMode raw values. */
typedef enum steel_ref_restitution_combine {
    STEEL_REF_RESTITUTION_AVERAGE = 0,
    STEEL_REF_RESTITUTION_MULTIPLY = 1,
    STEEL_REF_RESTITUTION_MINIMUM = 2,
    STEEL_REF_RESTITUTION_MAXIMUM = 3,
    STEEL_REF_RESTITUTION_GEOMETRIC_MEAN = 4
} steel_ref_restitution_combine;

/* Built-in primitive solver material combine enum (SteelModel.swift). */
typedef enum steel_ref_material_combine {
    STEEL_REF_MATERIAL_AVERAGE = 0,
    STEEL_REF_MATERIAL_MIN = 1,
    STEEL_REF_MATERIAL_MULTIPLY = 2,
    STEEL_REF_MATERIAL_MAX = 3
} steel_ref_material_combine;

/* ── Shared Math PODs ───────────────────────────────────────────────────── */

typedef struct steel_ref_vec2 {
    float x;
    float y;
} steel_ref_vec2;

typedef struct steel_ref_vec3 {
    float x;
    float y;
    float z;
} steel_ref_vec3;

typedef struct steel_ref_quat {
    float x;
    float y;
    float z;
    float w;
} steel_ref_quat;

typedef struct steel_ref_transform {
    steel_ref_vec3 pos;
    steel_ref_quat rot;
} steel_ref_transform;

typedef struct steel_ref_body_pose {
    int32_t body;
    steel_ref_vec3 position;
    steel_ref_quat rotation;
    steel_ref_vec3 linear_velocity;
    steel_ref_vec3 angular_velocity;
} steel_ref_body_pose;

/* ── Single Canonical Cross-Module Contact Stream ABI ───────────────────── */
/* Exact 64-byte layout matching Swift RigidContactRecord and Metal
 * RigidContactRecordGPU. Standard 4-byte alignment in C and C++ avoids
 * undefined behavior for C callers while remaining directly compatible with
 * 16-byte-aligned SIMD4/Metal buffers. */
typedef struct steel_ref_contact_record {
    int32_t shape_a;
    int32_t shape_b;
    int32_t world_index;
    int32_t feature;
    float point_a[3];
    float thickness_a;
    float point_b[3];
    float thickness_b;
    float normal[3]; /* unit normal A -> B */
    float friction;  /* combined dynamic friction */
} steel_ref_contact_record;

/* Exact 8-byte layout matching Swift RigidContactMaterial and Metal. */
typedef struct steel_ref_contact_material {
    float restitution;
    float static_friction; /* < 0 => reuse record.friction */
} steel_ref_contact_material;

typedef struct steel_ref_contact_stream {
    const steel_ref_contact_record* records;
    const steel_ref_contact_material* materials;
    int32_t count;
    int32_t candidate_count;
} steel_ref_contact_stream;

/* ── Registry Lifecycle ─────────────────────────────────────────────────── */

steel_ref_registry* steel_ref_registry_create(void);
void steel_ref_registry_destroy(steel_ref_registry* reg);

#ifdef __cplusplus
}
#endif

#endif /* STEEL_REF_BASE_H */
