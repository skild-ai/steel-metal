# From a scene folder to the solver model

`SteelSceneIO` reads Newton scene folders. For serial playback, `SteelNewtonScene`
converts them to a `SceneDescription` compiled by `SteelScene`. Colored playback
packs the scene folder into a `ColoredSceneInput`. See [Assets](Assets.md) for
import and [Newton feature parity](NewtonFeatureParity.md) for supported options.

## Frames, axes and coordinates

| Scene | Solver | Kind | Notes |
| --- | --- | --- | --- |
| `X_p` | `SteelJoint.parentAnchor` / `jointXp` | direct | Joint frame in the parent body frame. A free root can retain its authored parent attachment. |
| `X_c` | `SteelJoint.childAnchor` / `jointXc` | direct | |
| `axis` (per dof) | `SteelJoint.axis` / `jointAxis` (per joint) | direct for 1-dof joints | Steel normalizes it. Ball and free axes are the implicit basis. |
| `q` | `SteelModel.initialQ` | conversion | SteelModel fills neutral coordinates; overwrite with `joints.q` per joint in Steel joint order. Ball (qx qy qz qw) and free (px py pz qx qy qz qw) use the same order in both. |
| `q_start`, `qd_start` | `jointQStart`, `jointQdStart` | not needed | Rebuilt by SteelModel from types. |
| `dof_dim` | `SteelModel.jointD6LinearDofCount`, coordinate and DOF starts | direct | Splits a D6 joint into its translation and rotation axes. |
