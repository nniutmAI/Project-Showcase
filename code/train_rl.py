"""Unified PPO/SAC iterative trainer with EvalCallback & per-target JSON diagnostics."""

from __future__ import annotations

import argparse
import ctypes
import json
import sys
import time
from pathlib import Path

_SKLEARN_MSVCP = Path(r"D:\program\python3.12\Lib\site-packages\sklearn\.libs\msvcp140.dll")
if _SKLEARN_MSVCP.exists():
    ctypes.CDLL(str(_SKLEARN_MSVCP))

sys.modules["pyarrow"] = None  # type: ignore[assignment]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
from stable_baselines3 import PPO, SAC  # noqa: E402
from stable_baselines3.common.callbacks import EvalCallback  # noqa: E402
from stable_baselines3.common.monitor import Monitor  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv  # noqa: E402

from oscilloscope_env import BUTTON_TARGETS, KNOB_TARGETS, OscilloscopeEnv  # noqa: E402

LAB_DIR = Path(__file__).resolve().parent
CKPT_DIR = LAB_DIR / "checkpoints"
TB_DIR = LAB_DIR / "tb_logs"
LOG_DIR = LAB_DIR / "logs"


def _make_env(task: str, target: str, domain_rand: bool, reward_cfg: dict | None):
    def _init():
        return Monitor(OscilloscopeEnv(task=task, target=target, domain_rand=domain_rand, reward_cfg=reward_cfg))

    return _init


def _linear_schedule(initial_value: float, min_ratio: float = 0.1):
    def _fn(progress_remaining: float) -> float:
        return initial_value * (min_ratio + (1.0 - min_ratio) * progress_remaining)

    return _fn


def _evaluate_per_target(model, task: str, target: str, episodes_per_tgt: int = 10) -> dict:
    tgts = (BUTTON_TARGETS if task == "press" else KNOB_TARGETS) if target == "all" else (target,)
    breakdown = {}
    all_succ, all_safe, all_over, all_rew, all_f = [], [], [], [], []
    for t in tgts:
        env = OscilloscopeEnv(task=task, target=t, domain_rand=True)
        succs, safes, overs, rews, forces, extras = [], [], [], [], [], []
        for ep in range(episodes_per_tgt):
            obs, _ = env.reset(seed=1000 + ep)
            done = False
            ep_rew = 0.0
            last_info = {}
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, r, term, trunc, info = env.step(action)
                ep_rew += r
                last_info = info
                done = term or trunc
            succs.append(1.0 if last_info.get("is_success") else 0.0)
            safes.append(1.0 if last_info.get("is_safe_success") else 0.0)
            overs.append(1.0 if last_info.get("over_force") else 0.0)
            rews.append(ep_rew)
            forces.append(float(last_info.get("max_force_N", 0.0)))
            extras.append(float(last_info.get("depth_mm", last_info.get("knob_deg", 0.0))))
        env.close()
        metric_name = "mean_depth_mm" if task == "press" else "mean_knob_deg"
        breakdown[t] = {
            "success_rate": round(float(np.mean(succs)), 3),
            "safe_success_rate": round(float(np.mean(safes)), 3),
            "over_force_rate": round(float(np.mean(overs)), 3),
            "mean_reward": round(float(np.mean(rews)), 2),
            "mean_max_force_N": round(float(np.mean(forces)), 2),
            metric_name: round(float(np.mean(extras)), 2),
        }
        all_succ.extend(succs); all_safe.extend(safes); all_over.extend(overs)
        all_rew.extend(rews); all_f.extend(forces)
    return {
        "overall_success_rate": round(float(np.mean(all_succ)), 3),
        "overall_safe_success_rate": round(float(np.mean(all_safe)), 3),
        "overall_over_force_rate": round(float(np.mean(all_over)), 3),
        "overall_mean_reward": round(float(np.mean(all_rew)), 2),
        "overall_mean_max_force_N": round(float(np.mean(all_f)), 2),
        "per_target": breakdown,
    }


def _build_or_resume(args, env, reward_cfg: dict | None):
    lr_val = args.lr or 3e-4
    lr_sched = lr_val if args.no_lr_decay else _linear_schedule(lr_val, min_ratio=0.1)
    if args.resume:
        cls = PPO if args.algo == "ppo" else SAC
        custom = {"learning_rate": lr_sched, "lr_schedule": lr_sched}
        if args.algo == "ppo":
            custom["target_kl"] = args.target_kl
        model = cls.load(args.resume, env=env, device=args.device, custom_objects=custom)
        model.lr_schedule = lr_sched
        if args.algo == "ppo":
            model.target_kl = args.target_kl
        return model
    if args.algo == "ppo":
        return PPO(
            "MlpPolicy",
            env,
            learning_rate=lr_sched,
            n_steps=max(256, 2048 // max(args.n_envs, 1)),
            batch_size=128,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            target_kl=args.target_kl,
            ent_coef=args.ent_coef,
            policy_kwargs={"net_arch": {"pi": [256, 256], "vf": [256, 256]}, "log_std_init": -0.5},
            tensorboard_log=str(TB_DIR),
            device=args.device,
            verbose=1,
        )
    return SAC(
        "MlpPolicy",
        env,
        learning_rate=lr_sched,
        buffer_size=200_000,
        learning_starts=2_000,
        batch_size=256,
        tau=0.005,
        gamma=0.99,
        train_freq=1,
        gradient_steps=1,
        ent_coef="auto",
        policy_kwargs={"net_arch": [256, 256]},
        tensorboard_log=str(TB_DIR),
        device=args.device,
        verbose=1,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=["ppo", "sac"], default="ppo")
    ap.add_argument("--task", choices=["press", "turn"], default="press")
    ap.add_argument("--target", default="all")
    ap.add_argument("--timesteps", type=int, default=200_000)
    ap.add_argument("--n-envs", type=int, default=4)
    ap.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--no-lr-decay", action="store_true")
    ap.add_argument("--target-kl", type=float, default=0.02)
    ap.add_argument("--ent-coef", type=float, default=0.005)
    ap.add_argument("--resume", default="")
    ap.add_argument("--save-name", default="")
    ap.add_argument("--eval-freq", type=int, default=20_000)
    ap.add_argument("--eval-episodes", type=int, default=12)
    ap.add_argument("--reward-json", default="")
    ap.add_argument("--no-dr", action="store_true")
    args = ap.parse_args()

    save_name = args.save_name or f"{args.algo}_{args.task}_{args.target}"
    reward_cfg = json.loads(args.reward_json) if args.reward_json else None
    domain_rand = not args.no_dr
    for d in (CKPT_DIR, TB_DIR, LOG_DIR, CKPT_DIR / save_name):
        d.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    n_envs = args.n_envs if args.algo == "ppo" else 1
    fns = [_make_env(args.task, args.target, domain_rand, reward_cfg) for _ in range(n_envs)]
    env = SubprocVecEnv(fns) if n_envs > 1 else DummyVecEnv(fns)
    eval_env = DummyVecEnv([_make_env(args.task, args.target, domain_rand, reward_cfg)])
    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=str(CKPT_DIR / save_name),
        log_path=str(LOG_DIR / save_name),
        eval_freq=max(args.eval_freq // max(n_envs, 1), 1000),
        n_eval_episodes=args.eval_episodes,
        deterministic=True,
    )

    model = _build_or_resume(args, env, reward_cfg)
    model.learn(total_timesteps=args.timesteps, tb_log_name=save_name, callback=eval_cb, reset_num_timesteps=not bool(args.resume))
    final_zip = CKPT_DIR / f"{save_name}_final.zip"
    model.save(str(final_zip))
    env.close(); eval_env.close()

    # Evaluate final model & best_model (if exists)
    best_zip = CKPT_DIR / save_name / "best_model.zip"
    eval_model = (PPO if args.algo == "ppo" else SAC).load(str(best_zip if best_zip.exists() else final_zip), device="cpu")
    summary = {
        "save_name": save_name,
        "algo": args.algo,
        "task": args.task,
        "target": args.target,
        "timesteps": args.timesteps,
        "elapsed_s": round(time.time() - t0, 1),
        "best_zip": str(best_zip if best_zip.exists() else final_zip),
        "final_zip": str(final_zip),
        "eval": _evaluate_per_target(eval_model, args.task, args.target, episodes_per_tgt=10),
    }
    out_json = LOG_DIR / f"{save_name}_eval.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== ROUND EVALUATION SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
