# G1 motion tracking with the Steel endpoint adjoint

On an Apple silicon Mac with Xcode Command Line Tools and uv, run the training example from the checkout.

```sh
./Examples/G1Walking/train --output "$HOME/Documents/SteelPolicyData/G1Walking/my-run"
```

The default seed-0 recipe uses 5,000 updates, 64 collection worlds and 24 actor worlds. Each actor rollout spans 16 controls at 50 Hz. Steel advances two 10 ms Euler substeps per control with four serial PGS sweeps per substep, Nesterov acceleration and contact warm starting. The actor, critic and replay buffer start fresh. Set `--actor-worlds` to choose how many independent starts contribute to each update and `--horizon` to choose how many controls precede the critic bootstrap.

The replay buffer retains 512 collection controls per world by default. With 64 warmup controls and 2.5 collection controls per update, `--replay-steps 12564` retains every collection state in a 5,000-update run. The actor still samples the same number of starts and computes each gradient through its own Steel rollout.

Four sweeps reproduce the fast training recipe. The implicit adjoint assumes converged constraints on the recorded contact branch. Increase convergence with `--solver-iterations 32` when checking derivatives against hard steps.

The actor receives the discounted tracking reward, soft survival and a terminal critic value. The trainer records the actual policy actions and Steel states. It evaluates local loss derivatives in a batch, then walks backward through all controls. Each control carries state, observation-history and persistent-contact gradients into the preceding control. The resulting action gradients feed a single batched MLX policy update.

The trainer schedules each closed-loop control window between MLX and Steel using Metal shared events. A worker advances the physical state or the endpoint adjoint once its input is available. Every step retains its own output until the loss and gradient have consumed it. The independent reset probe runs on a separate stream and rejoins the same training update.

The launcher builds the MLX feedback extension in the local cache and builds this checkout’s Steel library and verifies the training walk against the upstream checksum. Training code and motion data are cached in `~/Library/Caches/steel-metal/g1-walk`. Set `STEEL_WALK_CACHE` to use a different directory. Logs and actor checkpoints go in the requested new output directory.

The tracking task and learning code come from M1Mimic-MLX, derived from XMimic. The included patch exposes the Steel simulator and actor-update hooks. The G1 walk is retargeted from Ubisoft La Forge’s LAFAN1 motion data. Ubisoft licenses the original data under [CC BY-NC-ND 4.0](https://github.com/ubisoft/ubisoft-laforge-animation-dataset/blob/master/license.txt). [Pinned M1Mimic-MLX](https://github.com/VittorioPastore/m1mic-mlx/tree/55e15ed1b5a2619d67670679e090cdec9fa3f86d) · [License](LICENSE.m1mic) · [Retargeted motion dataset](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset)

Use the left/right weight-sharing recipe with the same tracking objective and a single actor evaluation per control.

```sh
./Examples/G1Walking/train --mirror-policy --actor-worlds 16 --horizon 16 \
  --physics-substeps 2 --solver-iterations 4 --updates 5000 \
  --output "$HOME/Documents/SteelPolicyData/G1Walking/mirrored-seed0"
```

The G1 actor shares weights between left and right joints, including the sign changes for roll and yaw. Each update projects the actor gradient onto this symmetry before clipping and pools the observation and goal statistics for both sides. The critic still learns from the hard Steel trajectories. The exported policy uses the standard checkpoint format and runs in the existing player.
