#!/usr/bin/env python3
"""Write the README next to a steel-bench .gputrace capture (Documentation/Performance.md).

    capture_readme.py <name> <capture.txt> <profile.txt> <out.md>

capture.txt is steel-bench's --capture-gputrace output (frame, stats, command); profile.txt its
--profile output for the same scene and schedule. Kernels are grouped into the stages the capture's
debug groups show, in frame order, with the profiled GPU time per frame beside each.
"""
import re
import sys

# Kernel -> stage, in frame order (the debug groups of the capture).
STAGES = [
    ('collision · publish poses', ['fpgs_publish_motion']),
    ('collision · broad phase', ['bp_count', 'scan_blocks', 'scan_block_sums', 'scan_add_offsets', 'bp_scatter',
                                 'bp_rank_cells', 'bp_count_pairs', 'bp_emit_pairs', 'bp_finalize_pairs',
                                 'bp_count_hierarchy_pairs', 'bp_emit_hierarchy_pairs', 'bp_finalize_hierarchy_pairs']),
    ('collision · narrow phase', ['np_collide_analytic', 'np_collide_convex']),
    ('collision · contact export', ['rigid_contact_export_header', 'rigid_contact_export']),
    ('FPGS preparation (pair identities, warm-start history)',
     ['resident_contact_count', 'resident_contact_flag', 'resident_contact_isolate', 'contact_pairs_rank',
      'contact_pairs_begin', 'contact_pairs_insert_old', 'contact_pairs_identify', 'contact_pairs_allocate',
      'contact_pairs_slots', 'contact_pairs_release', 'contact_world_prefix', 'contact_pairs_compact',
      'contact_world_compact', 'contact_world_clear', 'contact_world_scatter', 'contact_world_validate',
      'contact_world_prepare']),
    ('FPGS dynamics (kinematics, mass matrix, factor, predictor)',
     ['fpgs_device_contact_params', 'fpgs_dynamics', 'fpgs_dynamics[cooperative]']),
    ('FPGS contacts (staged witnesses)', ['fpgs_external_contacts', 'fpgs_contacts', 'fpgs_contacts_refresh',
                                          'fpgs_contacts_capture_local']),
    ('FPGS row assembly', ['fpgs_build_rows', 'fpgs_build_rows[parallel]', 'fpgs_build_closure_rows', 'fpgs_pair_count',
                           'fpgs_pair_scan', 'fpgs_pair_fill', 'fpgs_friction_patch_fill']),
    ('FPGS response (Y = H^-1 J^T, diagonal, coloring)',
     ['fpgs_response', 'fpgs_prepare_closures', 'fpgs_prop_prepare', 'fpgs_color_roots', 'fpgs_color_survivors',
      'fpgs_color_greedy', 'fpgs_color_prefix', 'fpgs_color_body_scatter', 'fpgs_order_overflow',
      'fpgs_color_body_units', 'fpgs_precolored_meta', 'fpgs_precolored_count', 'fpgs_precolored_scatter']),
    ('FPGS warm start', ['fpgs_copy_dofs', 'fpgs_warm_seed', 'fpgs_warm_apply_generalized_prefix',
                         'fpgs_warm_apply_generalized_rows', 'fpgs_accept_warm_start', 'fpgs_contact_trees']),
    ('FPGS position solve (sweeps)', ['fpgs_gs_solve', 'fpgs_gs_solve_contact_pairs', 'fpgs_gs_solve_contact_pairs[tail]',
                                      'fpgs_gs_solve_contact_units', 'fpgs_gs_solve_contact_units[tail]',
                                      'fpgs_gs_solve_contact_overflow', 'fpgs_gs_solve_generalized',
                                      'fpgs_gs_solve_closures', 'fpgs_prop_solve_serial', 'fpgs_prop_solve_colored',
                                      'fpgs_adaptive_flow[predict]', 'fpgs_update_curvature_targets',
                                      'fpgs_begin_contact_correction']),
    ('FPGS warm persistence', ['fpgs_warm_clear_active_history', 'fpgs_warm_store', 'fpgs_fill_zero',
                               'fpgs_fracture_closures']),
    ('FPGS velocity solve', ['fpgs_velocity_rhs']),
    ('FPGS kinetic drift and integration', ['fpgs_adaptive_flow', 'fpgs_friction_patch_finish', 'fpgs_integrate']),
]


def main():
    name, capture, profile, out = sys.argv[1:5]
    cap = open(capture).read()
    prof = open(profile).read()
    kernels = {}
    for line in prof.splitlines():
        m = re.match(r'\s+(\S+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)%\s+(.*)$', line)
        if m:
            kernels[m.group(1)] = (int(m.group(2)), float(m.group(3)), float(m.group(4)), m.group(5))
    header = [l for l in prof.splitlines() if l.startswith(('scene', 'schedule', 'frame', 'profile'))]
    lines = [f'# {name}', '', '## What this capture holds', '']
    lines += ['    ' + l for l in cap.splitlines()]
    lines += ['', 'Exactly one frame step (one command buffer) at the frame index named above, after warm-up.',
              'Uninstrumented timing and the per-dispatch profile of the same schedule (profiling mode: one',
              'encoder per dispatch with timestamps, so absolute times are inflated; use them to rank):', '']
    lines += ['    ' + l for l in header]
    lines += ['', '## Stage tree (frame > substep > stage > sweep) with the profiled GPU time', '',
              '| Stage | Kernel | Dispatches/frame | Threadgroups x threads | ms/frame (profiled) | Share |',
              '| --- | --- | ---: | --- | ---: | ---: |']
    seen = set()
    for stage, names in STAGES:
        for k in names:
            if k in kernels:
                c, ms, share, shape = kernels[k]
                lines.append(f'| {stage} | `{k}` | {c} | {shape} | {ms:.3f} | {share:.1f}% |')
                seen.add(k)
    for k, (c, ms, share, shape) in kernels.items():
        if k not in seen:
            lines.append(f'| other | `{k}` | {c} | {shape} | {ms:.3f} | {share:.1f}% |')
    top = sorted(kernels.items(), key=lambda kv: -kv[1][1])[:3]
    lines += ['', 'Look first at: ' + ', '.join(f'`{k}` ({v[2]:.0f}%)' for k, v in top) + '.', '',
              '## How to read it in Xcode', '',
              '1. Double-click the `.gputrace` (Xcode opens it in the Metal debugger), or File > Open.',
              '2. Debug navigator (left, Cmd-7) > "View Frame By Call": the command buffer `steel run: N substeps`',
              '   contains the debug groups `substep i/N · collision|reused contacts` > stage (`FPGS dynamics`,',
              '   `FPGS contacts`, `FPGS row assembly`, `FPGS response`, `FPGS warm start`, `FPGS position solve`',
              '   > `sweep k/n` on the colored schedule, `FPGS warm persistence`, `FPGS velocity solve`,',
              '   `FPGS integration`); the collision encoders are labelled `broad phase`, `hierarchy expansion`,',
              '   `narrow phase`, `contact export`. Each dispatch shows its pipeline, named after its kernel.',
              '3. Click "Profile" (top bar, the gauge/replay button) to replay with timing. Then:',
              '   - Debug navigator > "View Frame By Pipeline State" (or the Performance timeline): GPU time per',
              '     pipeline; compare with the table above.',
              '   - Select a hot dispatch > Counters / "Performance" tab: limiter counters (ALU, memory,',
              '     occupancy) and the shader profiler (per-source-line cost) for that kernel.',
              '',
              '## Questions to answer from the profiled replay', '',
              '1. GPU time per pipeline for the three kernels above: does the ranking match the table?',
              '2. For the top kernel: occupancy, and which limiter is highest (ALU vs. buffer read latency vs.',
              '   threadgroup memory)? A single-SIMD-group kernel with low limiters everywhere is latency-bound.',
              '3. Shader profiler on the top kernel: which source lines carry the cost (device loads of row',
              '   data, the per-row reduction, or the velocity update)?',
              '4. Registers and spills of `fpgs_gs_solve`, `fpgs_dynamics` and `np_collide_convex` (pipeline',
              '   statistics in the pipeline-state view).', '']
    open(out, 'w').write('\n'.join(lines))


if __name__ == '__main__':
    main()
