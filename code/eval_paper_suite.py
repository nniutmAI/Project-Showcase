"""Comprehensive evaluation suite for Chapter 5 paper tables, latency, stress tests, and plots.

Covers Section 14 Tasks 1-4:
  Task 1: Multi-seed 180-episode evaluation (seeds 2026, 2027, 2028) for main visual students.
  Task 2: End-to-end single-frame RGB-D inference latency (CUDA/CPU) + DLS-OSC step latency (Hz).
  Task 3: Zero-shot camera extrinsics, oscilloscope yaw, and sensor degradation stress tests.
  Task 4: 2x3 contact-force & action-delta trace comparison (opt_v2 vs smooth_v1).
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import sys
import time
from pathlib import Path

_SKLEARN_MSVCP = Path(r"D:\program\python3.12\Lib\site-packages\sklearn\.libs\msvcp140.dll")
if _SKLEARN_MSVCP.exists():
    ctypes.CDLL(str(_SKLEARN_MSVCP))

sys.modules["pyarrow"] = None  # type: ignore[assignment]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import y1_o6_model  # noqa: E402,F401  # Must load before mujoco/torch on Windows
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from oscilloscope_env import BUTTON_TARGETS, OscilloscopeEnv  # noqa: E402
from train_visual_student import (  # noqa: E402
    BENCH_DEPTH_FAR_M,
    BENCH_DEPTH_NEAR_M,
    DEPTH_FAR_M,
    DEPTH_NEAR_M,
    IMG_SIZE,
    VisualCameraRenderer,
    VisualVisuomotorNet,
    _evaluate_visual_student,
    _render_views,
    extract_proprio_and_goal,
    preprocess_rgbd_frame,
)

LAB_DIR = Path(__file__).resolve().parent
CKPT_DIR = LAB_DIR / "checkpoints"
LOG_DIR = LAB_DIR / "logs"


def _load_student(ckpt_path: Path, device: torch.device) -> tuple[VisualVisuomotorNet, dict]:
    blob = torch.load(ckpt_path, map_location=device, weights_only=True)
    proprio_dim = int(blob.get("proprio_dim", 29))
    in_channels = int(blob.get("in_channels", 4))
    aux_head = bool(blob.get("aux_head", False))
    n_views = int(blob.get("n_views", 1))
    cam_names = list(blob.get("cameras") or [blob.get("camera", "cam_bench_d435i")])
    model = VisualVisuomotorNet(
        proprio_dim=proprio_dim, in_channels=in_channels, aux_head=aux_head, n_views=n_views
    ).to(device)
    model.load_state_dict(blob["state_dict"])
    model.eval()
    meta = {
        "checkpoint": str(ckpt_path),
        "proprio_dim": proprio_dim,
        "in_channels": in_channels,
        "aux_head": aux_head,
        "n_views": n_views,
        "cam_names": cam_names,
        "dual_frame": (n_views == 1 and in_channels == 8),
    }
    return model, meta


def _apply_degraded_rgbd(
    rgb_u8: np.ndarray,
    depth_m: np.ndarray,
    rng: np.random.Generator,
    cam_name: str,
    depth_bias_m: float,
    depth_sigma_m: float = 0.003,
    hole_prob: float = 0.05,
    rgb_gain_lim: float = 0.20,
    rgb_bias_lim: float = 0.06,
) -> np.ndarray:
    """Apply realistic structured-light depth degradation and lighting shift."""
    if cam_name == "cam_bench_d435i":
        d_near, d_far, d_blind = BENCH_DEPTH_NEAR_M, BENCH_DEPTH_FAR_M, BENCH_DEPTH_NEAR_M
    else:
        d_near, d_far, d_blind = DEPTH_NEAR_M, DEPTH_FAR_M, 0.095
    rgb = rgb_u8.astype(np.float32) / 255.0
    gain = float(rng.uniform(1.0 - rgb_gain_lim, 1.0 + rgb_gain_lim))
    bias = float(rng.uniform(-rgb_bias_lim, rgb_bias_lim))
    rgb = np.clip(rgb * gain + bias + rng.normal(0.0, 0.02, size=rgb.shape).astype(np.float32), 0.0, 1.0)
    dep_m = depth_m.astype(np.float32) + depth_bias_m + rng.normal(0.0, depth_sigma_m, size=depth_m.shape).astype(np.float32)
    dep = np.clip((dep_m - d_near) / (d_far - d_near), 0.0, 1.0)
    dep[depth_m < d_blind] = 0.0
    if hole_prob > 0.0:
        dep[rng.random(depth_m.shape) < hole_prob] = 0.0
    rgbd = np.concatenate([rgb, dep[..., None]], axis=-1)
    return np.transpose(rgbd, (2, 0, 1)).astype(np.float32)


def run_task1_multiseed(device: torch.device) -> dict:
    """Evaluate 3 core visual students across 3 seeds x 60 eps = 180 eps each."""
    print("\n=== TASK 1: Multi-seed 180-episode Evaluation ===")
    models = [
        ("bench_smooth_v1", CKPT_DIR / "visual_student_bench_smooth_v1.pt"),
        ("bench_opt_v2", CKPT_DIR / "visual_student_bench_opt_v2.pt"),
        ("wrist_rgbd_level_v2", CKPT_DIR / "visual_student_wrist_rgbd_level_v2.pt"),
    ]
    seeds = [2026, 2027, 2028]
    out: dict = {"seeds": seeds, "eps_per_btn_per_seed": 20, "models": {}}
    t_all = time.time()
    for tag, ckpt in models:
        if not ckpt.exists():
            print(f"  [SKIP] {ckpt} not found")
            continue
        student, meta = _load_student(ckpt, device)
        per_seed = {}
        sr_list, safe_list, over_list, wrong_list, f_list = [], [], [], [], []
        for s in seeds:
            res = _evaluate_visual_student(
                student,
                device,
                meta["cam_names"],
                episodes_per_tgt=20,
                eval_seed=s,
                save_strip=False,
                proprio_dim=meta["proprio_dim"],
                dual_frame=meta["dual_frame"],
            )
            per_seed[str(s)] = res
            sr_list.append(res["overall_success_rate"])
            safe_list.append(res["overall_safe_success_rate"])
            over_list.append(res["overall_over_force_rate"])
            wrong_list.append(res["overall_wrong_btn_rate"])
            f_list.append(res["overall_mean_max_force_N"])
            print(
                f"  {tag:20s} seed={s}: succ={res['overall_success_rate']*100:5.1f}% "
                f"safe={res['overall_safe_success_rate']*100:5.1f}% "
                f"over={res['overall_over_force_rate']*100:4.1f}% "
                f"wrong={res['overall_wrong_btn_rate']*100:4.1f}% "
                f"F={res['overall_mean_max_force_N']:.2f}N"
            )
        summary = {
            "total_episodes": 60 * len(seeds),
            "cameras": meta["cam_names"],
            "success_mean": round(float(np.mean(sr_list)), 4),
            "success_std": round(float(np.std(sr_list, ddof=0)), 4),
            "safe_mean": round(float(np.mean(safe_list)), 4),
            "safe_std": round(float(np.std(safe_list, ddof=0)), 4),
            "over_force_mean": round(float(np.mean(over_list)), 4),
            "over_force_std": round(float(np.std(over_list, ddof=0)), 4),
            "wrong_btn_mean": round(float(np.mean(wrong_list)), 4),
            "wrong_btn_std": round(float(np.std(wrong_list, ddof=0)), 4),
            "max_force_N_mean": round(float(np.mean(f_list)), 3),
            "max_force_N_std": round(float(np.std(f_list, ddof=0)), 3),
            "per_seed": per_seed,
        }
        out["models"][tag] = summary
        print(
            f"  --> {tag} 180ep MEAN±STD: succ={summary['success_mean']*100:.1f}±{summary['success_std']*100:.1f}% "
            f"safe={summary['safe_mean']*100:.1f}±{summary['safe_std']*100:.1f}% "
            f"F={summary['max_force_N_mean']:.2f}±{summary['max_force_N_std']:.2f}N"
        )
    out["elapsed_s"] = round(time.time() - t_all, 1)
    out_path = LOG_DIR / "paper_multiseed_180ep.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  Saved {out_path}")
    return out


def _bench_model_forward(student: VisualVisuomotorNet, meta: dict, dev: torch.device, n_warmup: int = 30, n_runs: int = 200) -> dict:
    student_dev = student.to(dev)
    student_dev.eval()
    x_img = torch.rand(1, meta["in_channels"], IMG_SIZE, IMG_SIZE, device=dev)
    x_prp = torch.rand(1, meta["proprio_dim"], device=dev)
    with torch.no_grad():
        for _ in range(n_warmup):
            _ = student_dev(x_img, x_prp)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        times_ms = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            _ = student_dev(x_img, x_prp)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "device": str(dev),
        "n_runs": n_runs,
        "mean_ms": round(float(arr.mean()), 4),
        "std_ms": round(float(arr.std()), 4),
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
    }


def run_task2_latency(device: torch.device) -> dict:
    """Measure single-frame RGB-D forward (CUDA/CPU) and DLS-OSC env step latency."""
    print("\n=== TASK 2: End-to-End Inference & Control Latency Benchmark ===")
    ckpt = CKPT_DIR / "visual_student_bench_smooth_v1.pt"
    out: dict = {"checkpoint": str(ckpt), "img_size": IMG_SIZE, "n_runs": 200}

    if torch.cuda.is_available():
        m_gpu, meta = _load_student(ckpt, torch.device("cuda"))
        out["forward_cuda"] = _bench_model_forward(m_gpu, meta, torch.device("cuda"))
    else:
        meta = _load_student(ckpt, torch.device("cpu"))[1]
        out["forward_cuda"] = None

    m_cpu, meta_cpu = _load_student(ckpt, torch.device("cpu"))
    out["forward_cpu"] = _bench_model_forward(m_cpu, meta_cpu, torch.device("cpu"))

    env = OscilloscopeEnv(task="press", target="ch1", domain_rand=False)
    env.reset(seed=2026)
    a = np.zeros(12, dtype=np.float64)
    a[0] = 0.1
    dls_ms, step_ms = [], []
    for _ in range(20):
        env._apply_dls_osc(a)
        env.step(a)
    env.reset(seed=2026)
    for _ in range(200):
        t0 = time.perf_counter()
        env._apply_dls_osc(a)
        dls_ms.append((time.perf_counter() - t0) * 1000.0)
        t1 = time.perf_counter()
        _, _, term, trunc, _ = env.step(a)
        step_ms.append((time.perf_counter() - t1) * 1000.0)
        if term or trunc:
            env.reset(seed=2026)
    env.close()

    dls_arr = np.asarray(dls_ms, dtype=np.float64)
    step_arr = np.asarray(step_ms, dtype=np.float64)
    out["dls_osc_solve"] = {
        "mean_ms": round(float(dls_arr.mean()), 4),
        "std_ms": round(float(dls_arr.std()), 4),
        "p95_ms": round(float(np.percentile(dls_arr, 95)), 4),
    }
    out["sim_env_step_20substeps"] = {
        "mean_ms": round(float(step_arr.mean()), 4),
        "std_ms": round(float(step_arr.std()), 4),
        "p95_ms": round(float(np.percentile(step_arr, 95)), 4),
    }
    cuda_mean = out["forward_cuda"]["mean_ms"] if out["forward_cuda"] else out["forward_cpu"]["mean_ms"]
    total_real_ms = cuda_mean + out["dls_osc_solve"]["mean_ms"]
    total_cpu_ms = out["forward_cpu"]["mean_ms"] + out["dls_osc_solve"]["mean_ms"]
    out["e2e_policy_plus_dls_cuda"] = {
        "mean_ms": round(float(total_real_ms), 4),
        "max_hz": round(float(1000.0 / total_real_ms), 1),
    }
    out["e2e_policy_plus_dls_cpu"] = {
        "mean_ms": round(float(total_cpu_ms), 4),
        "max_hz": round(float(1000.0 / total_cpu_ms), 1),
    }
    out_path = LOG_DIR / "paper_latency_bench.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  CUDA fwd: {out['forward_cuda']} | CPU fwd: {out['forward_cpu']}")
    print(f"  DLS-OSC: {out['dls_osc_solve']} | Sim step: {out['sim_env_step_20substeps']}")
    print(f"  E2E CUDA+DLS: {out['e2e_policy_plus_dls_cuda']} | CPU+DLS: {out['e2e_policy_plus_dls_cpu']}")
    print(f"  Saved {out_path}")
    return out


def _eval_stress_condition(
    student: VisualVisuomotorNet,
    meta: dict,
    device: torch.device,
    cond_cfg: dict,
    episodes_per_tgt: int = 10,
    eval_seed: int = 2026,
) -> dict:
    env = OscilloscopeEnv(task="press", target="ch1", domain_rand=True)
    cam_name = meta["cam_names"][0]
    cam = VisualCameraRenderer(env.model, cam_name=cam_name, domain_rand=False)
    base_pos = cam._base_pos.copy()
    base_quat = cam._base_quat.copy()
    base_fovy = float(env.model.cam_fovy[cam.cam_id])
    base_amb = env.model.vis.headlight.ambient.copy()
    base_scope_quat = env.model.body_quat[env._scope_bid].copy()
    rng = np.random.default_rng(eval_seed)

    succs, safes, overs, wrongs, forces = [], [], [], [], []
    per_btn: dict = {}
    for btn in BUTTON_TARGETS:
        env.target_spec = btn
        bs, bsafe, bover, bwrong, bf = [], [], [], [], []
        for ep in range(episodes_per_tgt):
            obs, _ = env.reset(seed=eval_seed + 974 + ep)
            # Scope yaw randomization
            yaw_deg = float(cond_cfg.get("scope_yaw_deg", 0.0))
            if yaw_deg > 0.0:
                ang = math.radians(float(rng.uniform(-yaw_deg, yaw_deg)))
                qz = np.array([math.cos(0.5 * ang), 0.0, 0.0, math.sin(0.5 * ang)], dtype=np.float64)
                q_out = np.zeros(4, dtype=np.float64)
                mujoco.mju_mulQuat(q_out, base_scope_quat, qz)
                env.model.body_quat[env._scope_bid] = q_out
            else:
                env.model.body_quat[env._scope_bid] = base_scope_quat.copy()
            # Camera extrinsics & fovy randomization
            pos_lim = float(cond_cfg.get("cam_pos_m", 0.005))
            rot_deg = float(cond_cfg.get("cam_rot_deg", 0.7))
            fovy_lim = float(cond_cfg.get("cam_fovy_deg", 0.0))
            env.model.cam_pos[cam.cam_id] = base_pos + rng.uniform(-pos_lim, pos_lim, size=3)
            if rot_deg > 0.0:
                axis = rng.normal(size=3)
                axis /= max(float(np.linalg.norm(axis)), 1e-8)
                ang = math.radians(float(rng.uniform(-rot_deg, rot_deg)))
                dq = np.array([math.cos(0.5 * ang), *(axis * math.sin(0.5 * ang))], dtype=np.float64)
                q_cam = np.zeros(4, dtype=np.float64)
                mujoco.mju_mulQuat(q_cam, base_quat, dq)
                env.model.cam_quat[cam.cam_id] = q_cam
            else:
                env.model.cam_quat[cam.cam_id] = base_quat.copy()
            env.model.cam_fovy[cam.cam_id] = base_fovy + float(rng.uniform(-fovy_lim, fovy_lim))
            amb_lim = 0.25 if cond_cfg.get("degrade", False) else 0.15
            env.model.vis.headlight.ambient[:] = np.clip(base_amb * float(rng.uniform(1.0 - amb_lim, 1.0 + amb_lim)), 0.15, 0.75)
            depth_bias_m = float(rng.uniform(-0.004, 0.004)) if cond_cfg.get("degrade", False) else 0.0
            mujoco.mj_forward(env.model, env.data)
            obs = env._get_obs(0.0)

            done, last_info = False, {}
            while not done:
                cam._rgb_r.update_scene(env.data, camera=cam_name)
                rgb = cam._rgb_r.render().copy()
                cam._dep_r.update_scene(env.data, camera=cam_name)
                dep = cam._dep_r.render().copy()
                if cond_cfg.get("degrade", False):
                    rgbd = _apply_degraded_rgbd(rgb, dep, rng, cam_name, depth_bias_m=depth_bias_m)
                else:
                    rgbd = preprocess_rgbd_frame(rgb, dep, add_noise=True, rng=rng, cam_name=cam_name)
                prop = extract_proprio_and_goal(obs, btn, proprio_dim=meta["proprio_dim"])
                with torch.no_grad():
                    act = student(
                        torch.from_numpy(rgbd[None]).to(device),
                        torch.from_numpy(prop[None]).to(device),
                    ).cpu().numpy()[0]
                obs, _, term, trunc, last_info = env.step(act)
                done = term or trunc
            bs.append(1.0 if last_info.get("is_success") else 0.0)
            bsafe.append(1.0 if last_info.get("is_safe_success") else 0.0)
            bover.append(1.0 if last_info.get("over_force") else 0.0)
            bwrong.append(1.0 if last_info.get("wrong_btn") else 0.0)
            bf.append(float(last_info.get("max_force_N", 0.0)))
        per_btn[btn] = {
            "success_rate": round(float(np.mean(bs)), 3),
            "safe_success_rate": round(float(np.mean(bsafe)), 3),
            "over_force_rate": round(float(np.mean(bover)), 3),
            "wrong_btn_rate": round(float(np.mean(bwrong)), 3),
            "mean_max_force_N": round(float(np.mean(bf)), 2),
        }
        succs.extend(bs); safes.extend(bsafe); overs.extend(bover); wrongs.extend(bwrong); forces.extend(bf)

    # Restore base model state cleanly
    env.model.cam_pos[cam.cam_id] = base_pos
    env.model.cam_quat[cam.cam_id] = base_quat
    env.model.cam_fovy[cam.cam_id] = base_fovy
    env.model.vis.headlight.ambient[:] = base_amb
    env.model.body_quat[env._scope_bid] = base_scope_quat
    cam.close()
    env.close()
    return {
        "episodes_total": len(succs),
        "success_rate": round(float(np.mean(succs)), 3),
        "safe_success_rate": round(float(np.mean(safes)), 3),
        "over_force_rate": round(float(np.mean(overs)), 3),
        "wrong_btn_rate": round(float(np.mean(wrongs)), 3),
        "mean_max_force_N": round(float(np.mean(forces)), 2),
        "per_target": per_btn,
        "config": cond_cfg,
    }


def run_task3_stress(device: torch.device, ckpt_path: Path, out_path: Path) -> dict:
    """Run 7-condition camera, yaw, and sensor degradation stress test."""
    print(f"\n=== TASK 3: Stress Test ({ckpt_path.name}) ===")
    student, meta = _load_student(ckpt_path, device)
    conditions = [
        ("nominal", {"cam_pos_m": 0.005, "cam_rot_deg": 0.7, "cam_fovy_deg": 0.0, "scope_yaw_deg": 0.0, "degrade": False}),
        ("cam_small", {"cam_pos_m": 0.020, "cam_rot_deg": 3.0, "cam_fovy_deg": 0.0, "scope_yaw_deg": 0.0, "degrade": False}),
        ("cam_wide", {"cam_pos_m": 0.050, "cam_rot_deg": 8.0, "cam_fovy_deg": 2.0, "scope_yaw_deg": 0.0, "degrade": False}),
        ("scope_yaw_3deg", {"cam_pos_m": 0.005, "cam_rot_deg": 0.7, "cam_fovy_deg": 0.0, "scope_yaw_deg": 3.0, "degrade": False}),
        ("scope_yaw_5deg", {"cam_pos_m": 0.005, "cam_rot_deg": 0.7, "cam_fovy_deg": 0.0, "scope_yaw_deg": 5.0, "degrade": False}),
        ("sensor_degrade", {"cam_pos_m": 0.005, "cam_rot_deg": 0.7, "cam_fovy_deg": 0.0, "scope_yaw_deg": 0.0, "degrade": True}),
        ("combined_realistic", {"cam_pos_m": 0.020, "cam_rot_deg": 3.0, "cam_fovy_deg": 0.0, "scope_yaw_deg": 0.0, "degrade": True}),
    ]
    t0 = time.time()
    results = {}
    for name, cfg in conditions:
        r = _eval_stress_condition(student, meta, device, cfg, episodes_per_tgt=10, eval_seed=2026)
        results[name] = r
        print(
            f"  {name:20s}: succ={r['success_rate']*100:5.1f}% safe={r['safe_success_rate']*100:5.1f}% "
            f"over={r['over_force_rate']*100:4.1f}% wrong={r['wrong_btn_rate']*100:4.1f}% "
            f"F={r['mean_max_force_N']:.2f}N"
        )
    out = {
        "checkpoint": str(ckpt_path),
        "cameras": meta["cam_names"],
        "episodes_per_condition": 30,
        "eval_seed": 2026,
        "elapsed_s": round(time.time() - t0, 1),
        "conditions": results,
    }
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  Saved {out_path}")
    return out


def _rollout_trace(student: VisualVisuomotorNet, meta: dict, device: torch.device, btn: str) -> tuple[np.ndarray, np.ndarray]:
    env = OscilloscopeEnv(task="press", target=btn, domain_rand=False)
    cams = [VisualCameraRenderer(env.model, cam_name=cn, domain_rand=False) for cn in meta["cam_names"]]
    rng = np.random.default_rng(2026)
    obs, _ = env.reset(seed=2026)
    forces, da_xyz = [], []
    prev_a = None
    done = False
    while not done:
        rgbd, _ = _render_views(cams, env.data, add_noise=False, rng=rng)
        prop = extract_proprio_and_goal(obs, btn, proprio_dim=meta["proprio_dim"])
        with torch.no_grad():
            act = student(
                torch.from_numpy(rgbd[None]).to(device),
                torch.from_numpy(prop[None]).to(device),
            ).cpu().numpy()[0]
        obs, _, term, trunc, info = env.step(act)
        forces.append(float(info.get("force_N", 0.0)))
        if prev_a is not None:
            da_xyz.append(float(np.linalg.norm(act[:3] - prev_a[:3])))
        else:
            da_xyz.append(0.0)
        prev_a = act.copy()
        done = term or trunc
    for c in cams:
        c.close()
    env.close()
    return np.asarray(forces), np.asarray(da_xyz)


def run_task4_plot(device: torch.device) -> Path:
    """Save 2x3 Chinese comparison figure of contact force and action delta (opt_v2 vs smooth_v1)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    print("\n=== TASK 4: opt_v2 vs smooth_v1 Trace Plot ===")
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    opt_m, opt_meta = _load_student(CKPT_DIR / "visual_student_bench_opt_v2.pt", device)
    sm_m, sm_meta = _load_student(CKPT_DIR / "visual_student_bench_smooth_v1.pt", device)
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 6.8), dpi=150)
    titles = {"ch1": "CH1 通道按键（上下旋钮夹缝）", "default": "Default Setup 按键", "auto": "Auto 按键"}

    for col, btn in enumerate(BUTTON_TARGETS):
        f_opt, da_opt = _rollout_trace(opt_m, opt_meta, device, btn)
        f_sm, da_sm = _rollout_trace(sm_m, sm_meta, device, btn)
        t_opt, t_sm = np.arange(len(f_opt)) * 0.04, np.arange(len(f_sm)) * 0.04

        ax_f = axes[0, col]
        ax_f.plot(t_opt, f_opt, color="#d9534f", lw=1.7, alpha=0.9, label="bench_opt_v2（平滑前）")
        ax_f.plot(t_sm, f_sm, color="#2563eb", lw=2.0, label="bench_smooth_v1（平滑后）")
        ax_f.axhline(8.0, color="#6b7280", ls="--", lw=1.0, label="安全上限 8.0 N")
        ax_f.set_title(titles[btn], fontsize=11, fontweight="bold")
        ax_f.set_ylabel("接触力 (N)" if col == 0 else "")
        ax_f.grid(True, ls="--", alpha=0.35)
        if col == 0:
            ax_f.legend(fontsize=8, loc="upper left")

        ax_a = axes[1, col]
        ax_a.plot(t_opt, da_opt, color="#d9534f", lw=1.5, alpha=0.85, label="bench_opt_v2")
        ax_a.plot(t_sm, da_sm, color="#2563eb", lw=1.9, label="bench_smooth_v1")
        ax_a.set_xlabel("时间 (s)")
        ax_a.set_ylabel("末端动作变化 ||Δa_xyz||" if col == 0 else "")
        ax_a.grid(True, ls="--", alpha=0.35)
        ax_a.text(
            0.97, 0.92,
            f"均值: {da_opt.mean():.3f} → {da_sm.mean():.3f}",
            transform=ax_a.transAxes, ha="right", va="top", fontsize=8,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cbd5e1", alpha=0.9),
        )

    fig.suptitle("视觉学生策略平滑正则化前后对比：接触力与末端动作变化（标称工况）", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_png = LAB_DIR / "paper_opt_vs_smooth_traces.png"
    fig.savefig(out_png)
    plt.close(fig)
    print(f"  Saved {out_png}")
    return out_png


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="1,2,3,4", help="Comma-separated tasks to run")
    ap.add_argument("--stress-ckpt", default=str(CKPT_DIR / "visual_student_bench_smooth_v1.pt"))
    ap.add_argument("--stress-out", default=str(LOG_DIR / "paper_stress_test.json"))
    args = ap.parse_args()

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[PaperSuite] device={device} tasks={args.tasks}")
    wanted = {t.strip() for t in args.tasks.split(",") if t.strip()}
    if "1" in wanted:
        run_task1_multiseed(device)
    if "2" in wanted:
        run_task2_latency(device)
    if "3" in wanted:
        run_task3_stress(device, Path(args.stress_ckpt), Path(args.stress_out))
    if "4" in wanted:
        run_task4_plot(device)
    print("\n[PaperSuite] DONE.")


if __name__ == "__main__":
    main()
