"""Launch interactive MuJoCo 3D viewer (manual sliders or live trained PPO/SAC playback)."""

from __future__ import annotations

import argparse
import ctypes
import sys
import time
from pathlib import Path

_SKLEARN_MSVCP = Path(r"D:\program\python3.12\Lib\site-packages\sklearn\.libs\msvcp140.dll")
if _SKLEARN_MSVCP.exists():
    ctypes.CDLL(str(_SKLEARN_MSVCP))

import mujoco  # noqa: E402
import mujoco.viewer  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from y1_o6_model import DEFAULT_CTRL, build_y1_o6_model  # noqa: E402


def _step_smooth_render(env, action, viewer, speed: float = 1.0):
    """Run identical physics to env.step() while syncing the viewer every 4 substeps (~125 Hz)."""
    import numpy as np

    a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
    env._apply_dls_osc(a)
    f_sum, f_obs_sum = 0.0, 0.0
    sub_dt = 0.008 / max(float(speed), 0.1)
    for k in range(env.frame_skip):
        mujoco.mj_step(env.model, env.data)
        f_tot, _, f_obs = env._contact_forces_n()
        f_sum += f_tot
        f_obs_sum += f_obs
        if viewer is not None and (k + 1) % 4 == 0:
            viewer.sync()
            time.sleep(sub_dt)
    f_mean = f_sum / float(env.frame_skip)
    f_obs_mean = f_obs_sum / float(env.frame_skip)
    env._step_count += 1
    rew, terminated, info = env._compute_reward(a, f_mean, f_obs_mean)
    env._prev_action = a
    truncated = env._step_count >= env.max_steps
    return env._get_obs(f_mean), float(rew), terminated, truncated, info


def _retract_and_return_smooth(
    env,
    viewer,
    speed: float = 1.0,
    retract_dist_m: float = 0.050,
    max_retract_steps: int = 35,
    return_steps: int = 28,
) -> dict:
    """Phase 1: pure-Jp straight-line `-X` safe retract; Phase 2: smooth return to DEFAULT_CTRL."""
    import numpy as np

    p_start = env.data.site_xpos[env._sid_idx].copy()
    wp = np.array([p_start[0] - retract_dist_m, p_start[1], p_start[2]], dtype=np.float64)
    q_hand_hold = env.data.qpos[env._act_qadr[6:]].copy()
    arm_qadr, arm_vadr = env._act_qadr[:6], env._act_vadr[:6]
    damp = (0.04 ** 2) * np.eye(3, dtype=np.float64)
    sub_dt = 0.008 / max(float(speed), 0.1)
    max_step_obs_f = 0.0
    retracted_mm = 0.0

    for _ in range(max_retract_steps):
        if viewer is not None and not viewer.is_running():
            break
        p_idx = env.data.site_xpos[env._sid_idx]
        dx = np.clip(wp - p_idx, -0.0025, 0.0025)
        mujoco.mj_jacSite(env.model, env.data, env._jacp, env._jacr, env._sid_idx)
        jp = env._jacp[:, arm_vadr]
        dq_arm = np.clip(jp.T @ np.linalg.solve(jp @ jp.T + damp, dx), -0.025, 0.025)
        q_arm = env.data.qpos[arm_qadr]
        env.data.ctrl[:6] = np.clip(q_arm + dq_arm, env._ctrl_lo[:6], env._ctrl_hi[:6])
        env.data.ctrl[6:] = np.clip(q_hand_hold, env._ctrl_lo[6:], env._ctrl_hi[6:])
        f_obs_sum = 0.0
        for k in range(env.frame_skip):
            mujoco.mj_step(env.model, env.data)
            _, _, f_obs = env._contact_forces_n()
            f_obs_sum += f_obs
            if viewer is not None and (k + 1) % 4 == 0:
                viewer.sync()
                time.sleep(sub_dt)
        max_step_obs_f = max(max_step_obs_f, f_obs_sum / float(env.frame_skip))
        retracted_mm = float((p_start[0] - env.data.site_xpos[env._sid_idx][0]) * 1000.0)
        if retracted_mm >= retract_dist_m * 1000.0 - 2.0:
            break

    q_now = env.data.qpos[env._act_qadr].copy()
    target_ctrl = np.asarray(DEFAULT_CTRL, dtype=np.float64)
    for s in range(1, return_steps + 1):
        if viewer is not None and not viewer.is_running():
            break
        alpha = float(s) / float(return_steps)
        cmd = (1.0 - alpha) * q_now + alpha * target_ctrl
        env.data.ctrl[:] = np.clip(cmd, env._ctrl_lo, env._ctrl_hi)
        for k in range(env.frame_skip):
            mujoco.mj_step(env.model, env.data)
            if viewer is not None and (k + 1) % 4 == 0:
                viewer.sync()
                time.sleep(sub_dt)

    return {
        "retract_dist_mm": round(retracted_mm, 2),
        "retract_max_obs_force_N": round(max_step_obs_f, 2),
    }


def _run_policy(
    model_path: str, algo: str, task: str, target: str, speed: float = 1.0, retract: bool = True
) -> None:
    sys.modules["pyarrow"] = None  # type: ignore[assignment]
    from stable_baselines3 import PPO, SAC

    from oscilloscope_env import OscilloscopeEnv

    env = OscilloscopeEnv(task=task, target=target, domain_rand=False)
    policy = (PPO if algo == "ppo" else SAC).load(model_path, device="cpu")
    obs, _ = env.reset()
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        while viewer.is_running():
            action, _ = policy.predict(obs, deterministic=True)
            obs, _, term, trunc, info = _step_smooth_render(env, action, viewer, speed=speed)
            if term or trunc:
                if task == "press" and retract:
                    ret = _retract_and_return_smooth(env, viewer, speed=speed)
                    print(
                        f"[Press+Retract] target={info.get('target')} safe={info.get('is_safe_success')} "
                        f"F_press={info.get('max_force_N', 0.0):.2f}N "
                        f"retract={ret['retract_dist_mm']:.1f}mm F_ret={ret['retract_max_obs_force_N']:.2f}N"
                    )
                else:
                    time.sleep(0.7)
                obs, _ = env.reset()
    env.close()


def _run_visual_policy(
    ckpt_path: str, target: str, speed: float = 1.0, retract: bool = True
) -> None:
    sys.modules["pyarrow"] = None  # type: ignore[assignment]
    import numpy as np
    import torch

    from oscilloscope_env import BUTTON_TARGETS, OscilloscopeEnv
    from train_visual_student import VisualCameraRenderer, VisualVisuomotorNet, extract_proprio_and_goal

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    blob = torch.load(ckpt_path, map_location=device, weights_only=True)
    proprio_dim = int(blob.get("proprio_dim", 29))
    in_channels = int(blob.get("in_channels", 4))
    aux_head = bool(blob.get("aux_head", False))
    n_views = int(blob.get("n_views", 1))
    cam_names = list(blob.get("cameras") or [blob.get("camera", "cam_bench_d435i")])
    dual_frame = n_views == 1 and in_channels == 8
    net = VisualVisuomotorNet(
        proprio_dim=proprio_dim, in_channels=in_channels, aux_head=aux_head, n_views=n_views
    ).to(device)
    net.load_state_dict(blob["state_dict"])
    net.eval()
    init_tgt = BUTTON_TARGETS[0] if target == "all" else target
    env = OscilloscopeEnv(task="press", target=init_tgt, domain_rand=False)
    cams = [VisualCameraRenderer(env.model, cam_name=cn, domain_rand=False) for cn in cam_names]
    rng = np.random.default_rng(0)
    idx = 0
    obs, _ = env.reset()
    rgbd_init = None
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        while viewer.is_running():
            if len(cams) == 1:
                rgbd, _ = cams[0].render_rgbd(env.data, add_noise=False, rng=rng)
            else:
                rgbd = np.concatenate([c.render_rgbd(env.data, add_noise=False, rng=rng)[0] for c in cams], axis=0)
            if rgbd_init is None:
                rgbd_init = rgbd
            inp_img = np.concatenate([rgbd_init, rgbd], axis=0) if dual_frame else rgbd
            prop = extract_proprio_and_goal(obs, env.current_target, proprio_dim=proprio_dim)
            with torch.no_grad():
                action = net(
                    torch.from_numpy(inp_img[None]).to(device),
                    torch.from_numpy(prop[None]).to(device),
                ).cpu().numpy()[0]
            obs, _, term, trunc, info = _step_smooth_render(env, action, viewer, speed=speed)
            if term or trunc:
                if retract:
                    ret = _retract_and_return_smooth(env, viewer, speed=speed)
                    print(
                        f"[Visual+Retract] target={info.get('target')} safe={info.get('is_safe_success')} "
                        f"F_press={info.get('max_force_N', 0.0):.2f}N "
                        f"retract={ret['retract_dist_mm']:.1f}mm F_ret={ret['retract_max_obs_force_N']:.2f}N"
                    )
                else:
                    time.sleep(0.7)
                if target == "all":
                    idx = (idx + 1) % len(BUTTON_TARGETS)
                    env.target_spec = BUTTON_TARGETS[idx]
                obs, _ = env.reset()
                rgbd_init = None
    for c in cams:
        c.close()
    env.close()


LAB_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = str(LAB_DIR / "checkpoints/r10f_ppo_press_smooth/best_model.zip")
DEFAULT_VISUAL_MODEL = str(LAB_DIR / "checkpoints/visual_student_bench_smooth_robust_v2.pt")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        nargs="?",
        const=DEFAULT_MODEL,
        default="",
        help="PPO/SAC .zip checkpoint path (defaults to r10f_ppo_press_smooth/best_model.zip if flag is passed alone).",
    )
    parser.add_argument(
        "--visual-model",
        nargs="?",
        const=DEFAULT_VISUAL_MODEL,
        default="",
        help="RGB-D visual student .pt checkpoint path (defaults to visual_student_bench_smooth_robust_v2.pt if flag is passed alone).",
    )
    parser.add_argument("--algo", choices=["ppo", "sac"], default="ppo")
    parser.add_argument("--task", choices=["press", "turn"], default="press")
    parser.add_argument("--target", default="all")
    parser.add_argument("--speed", type=float, default=1.0, help="Playback speed multiplier (e.g. 0.5 for slow-mo).")
    parser.add_argument("--no-retract", action="store_true", help="Disable straight-line -X safe retract and smooth return after press.")
    args = parser.parse_args()

    if args.visual_model:
        _run_visual_policy(args.visual_model, args.target, speed=args.speed, retract=not args.no_retract)
        return
    if args.model:
        _run_policy(args.model, args.algo, args.task, args.target, speed=args.speed, retract=not args.no_retract)
        return

    model = build_y1_o6_model(include_adapter=True, include_oscilloscope=True)
    data = mujoco.MjData(model)
    data.ctrl[:] = DEFAULT_CTRL
    for _ in range(300):
        mujoco.mj_step(model, data)
    mujoco.viewer.launch(model, data)


if __name__ == "__main__":
    main()
