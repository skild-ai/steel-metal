"""Train the G1 motion tracker from a fresh actor, critic and replay buffer."""

import argparse
import ctypes
import json
import os
import time
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import mlx.core as mx
import numpy as np
from m1mic.config import Config
from m1mic.runtime import RunLog
from rollout import WalkTrainer

objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
objc.objc_autoreleasePoolPush.restype = ctypes.c_void_p
objc.objc_autoreleasePoolPop.argtypes = [ctypes.c_void_p]


@contextmanager
def autorelease_pool():
    pool = objc.objc_autoreleasePoolPush()
    try:
        yield
    finally:
        objc.objc_autoreleasePoolPop(pool)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="A new directory for checkpoints and logs")
    parser.add_argument("--updates", type=int, default=5000)
    parser.add_argument("--actor-worlds", type=int, default=24, help="Independent replay starts per actor update")
    parser.add_argument("--horizon", type=int, default=16, help="Controls before the terminal critic bootstrap")
    parser.add_argument(
        "--replay-steps", type=int, default=512,
        help="Number of collection controls retained per world for sampling rollout starts",
    )
    parser.add_argument("--mirror-policy", action="store_true", help="Share actor weights across left and right G1 motions")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--warm-start", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--nesterov", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--solver-iterations",
        type=int,
        default=4,
        help="PGS iterations per physics substep",
    )
    parser.add_argument("--physics-substeps", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    if args.updates < 1:
        parser.error("--updates must be positive")
    if args.solver_iterations < 1:
        parser.error("--solver-iterations must be positive")

    if args.replay_steps < 1:
        parser.error("--replay-steps must be positive")
    if args.actor_worlds < 1 or args.horizon < 1:
        parser.error("--actor-worlds and --horizon must be positive")
    if args.actor_worlds * args.horizon < Config.critic_minibatches:
        parser.error("The rollout must have at least one transition per critic minibatch")

    out = args.output or (
        Path.home() / "Documents/SteelPolicyData/G1Walking" / datetime.now().strftime("%Y%m%d-%H%M%S")
    )
    out = out.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=False)
    cfg = Config(
        num_envs=64,
        pi_batch=args.actor_worlds,
        horizon=args.horizon,
        buffer_steps=args.replay_steps,
        wm_batch=128,
        wm_hidden="512,512,512",
        enc_hidden="512,256,128",
        dec_hidden="512,256,128",
        ckpt_every=250,
        log_every=50,
        iterations=args.updates,
        seed=args.seed,
        motion_dir=os.environ["STEEL_WALK_MOTIONS"],
        clips="walk1_subject1",
        log_dir=str(out),
        threads=5,
        cache_gb=0.125,
    )
    meta = {
        **asdict(cfg),
        "collection_engine": "steel",
        "world_model": None,
        "mirror_policy": args.mirror_policy,
        "solver_commit": os.environ.get("STEEL_SOLVER_COMMIT", "unknown"),
        "preset": "newton",
        "backward_method": "single_pass_implicit_endpoint",
        "physics_substeps": args.physics_substeps,
        "physics_dt_s": 0.02 / args.physics_substeps,
        "collision_refresh_substeps": args.physics_substeps,
        "actor_tapes_per_control": args.physics_substeps,
        "solver_iterations": args.solver_iterations,
        "contact_warmstart": args.warm_start,
        "nesterov": args.nesterov,
    }
    for key in ("motion_dir", "log_dir"):
        del meta[key]
    (out / "args.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(
        f"Training {args.updates} updates. Checkpoints and train_log.csv will be written to {out}",
        flush=True,
    )
    mx.set_memory_limit(2_000_000_000)
    run = WalkTrainer(
        cfg,
        warm_start=args.warm_start,
        nesterov=args.nesterov,
        solver_iterations=args.solver_iterations,
        physics_substeps=args.physics_substeps,
        mirror_policy=args.mirror_policy,
    )
    run.init()
    log = RunLog(run, cfg, time.time(), meta)
    try:
        log.checkpoint(0, 0.0, 0)
        run.warmup(cfg.warmup_steps)
        for step in range(1, cfg.iterations + 1):
            with autorelease_pool():
                stats = run.iteration()
                if run.nonfinite or not np.isfinite([stats["pi"], stats["v"], stats["gn"]]).all():
                    raise FloatingPointError(f"Nonfinite actor or critic update at step {step}")
                log.add(step, stats)
    finally:
        log.close()
        for tape in run.tapes:
            tape.close()
        run.steel.close()
        run.sim.native.close()
        if run.penv is not None:
            run.penv.native.close()


if __name__ == "__main__":
    main()
