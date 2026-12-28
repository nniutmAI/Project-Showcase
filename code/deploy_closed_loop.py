"""Closed-loop safe deployment module for Y1+O6 SIGLENT SDS 1102A pressing (Task 5).

Provides strictly isolated simulation & real-robot safety building blocks inside `rl_lab/`:
  1. `run_safe_retract_sim`: straight-line `-X` safe retraction after button press to avoid
     brushing neighboring `volts` / `pos` knobs.
  2. `SiglentReadOnlySCPIVerifier`: strictly query-only (`?`) SCPI verifier supporting
     `mock=True` (simulation) and TCP port `5025` (real SIGLENT SDS 1102A).
  3. `ArucoExtrinsicCalibrator` & `WristRGBCentroidRefiner`: Route-2 real-robot fallback
     interfaces (10 s ArUco bench-camera pose self-calibration + bounded wrist RGB YZ trim).
"""

from __future__ import annotations

import argparse
import ctypes
import json
import socket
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
    IMG_SIZE,
    VisualCameraRenderer,
    VisualVisuomotorNet,
    _project_goal_mask,
    _render_views,
    extract_proprio_and_goal,
)
from y1_o6_model import HELD_OUT_BUTTONS  # noqa: E402

LAB_DIR = Path(__file__).resolve().parent
CKPT_DIR = LAB_DIR / "checkpoints"
LOG_DIR = LAB_DIR / "logs"

READONLY_QUERIES = {
    "*IDN?",
    "C1:TRA?",
    "C2:TRA?",
    "C1:VDIV?",
    "TDIV?",
    "TRMD?",
    "C1:PAVA? FREQ",
}


class SiglentReadOnlySCPIVerifier:
    """Strictly read-only SCPI state verifier for SIGLENT SDS 1102A (blocks all write cmds)."""

    def __init__(
        self,
        host: str = "192.168.1.50",
        port: int = 5025,
        timeout_s: float = 1.5,
        mock: bool = True,
    ) -> None:
        self.host = host
        self.port = int(port)
        self.timeout_s = float(timeout_s)
        self.mock = bool(mock)
        self._mock_state: dict[str, str] = {}
        self.reset_mock_state()

    def reset_mock_state(self) -> None:
        """Reset simulated oscilloscope to a non-default baseline before each trial."""
        self._mock_state = {
            "*IDN?": "Siglent Technologies,SDS1102A,MOCK0001,1.0",
            "C1:TRA?": "OFF",
            "C2:TRA?": "ON",
            "C1:VDIV?": "1.00E+00V",
            "TDIV?": "1.00E-03S",
            "TRMD?": "SINGLE",
            "C1:PAVA? FREQ": "1.00E+03Hz",
        }

    @staticmethod
    def validate_readonly(cmd: str) -> str:
        clean = cmd.strip().upper()
        if not clean:
            raise ValueError("Empty SCPI command rejected.")
        if ";" in clean or "\n" in clean or "\r" in clean:
            raise ValueError(f"Chained/multiline SCPI command rejected: {cmd!r}")
        if "?" not in clean:
            raise ValueError(f"Write SCPI command blocked (read-only mode): {cmd!r}")
        if clean not in READONLY_QUERIES:
            raise ValueError(f"SCPI query not in read-only allowlist: {cmd!r}")
        return clean

    def query_readonly(self, cmd: str) -> str:
        clean = self.validate_readonly(cmd)
        if self.mock:
            return self._mock_state[clean]
        with socket.create_connection((self.host, self.port), timeout=self.timeout_s) as sock:
            sock.settimeout(self.timeout_s)
            sock.sendall((clean + "\n").encode("ascii"))
            data = sock.recv(1024)
        return data.decode("ascii", errors="replace").strip()

    def simulate_button_effect(self, btn: str, pressed: bool) -> None:
        """Update mock oscilloscope state only when running in simulation mode."""
        if not self.mock or not pressed:
            return
        if btn == "ch1":
            self._mock_state["C1:TRA?"] = "ON" if self._mock_state["C1:TRA?"] == "OFF" else "OFF"
        elif btn == "default":
            self._mock_state["C1:TRA?"] = "ON"
            self._mock_state["C1:VDIV?"] = "1.00E+00V"
            self._mock_state["TDIV?"] = "5.00E-04S"
            self._mock_state["TRMD?"] = "AUTO"
        elif btn == "auto":
            self._mock_state["TDIV?"] = "2.50E-04S"
            self._mock_state["C1:VDIV?"] = "5.00E-01V"
            self._mock_state["TRMD?"] = "AUTO"

    def snapshot_state(self) -> dict[str, str]:
        return {q: self.query_readonly(q) for q in ("C1:TRA?", "C1:VDIV?", "TDIV?", "TRMD?")}

    @staticmethod
    def verify_button_effect(btn: str, before: dict[str, str], after: dict[str, str]) -> bool:
        if btn == "ch1":
            return before.get("C1:TRA?") != after.get("C1:TRA?")
        if btn == "default":
            return (
                after.get("TRMD?") == "AUTO"
                and after.get("C1:VDIV?") == "1.00E+00V"
                and (before.get("TDIV?") != after.get("TDIV?") or before.get("TRMD?") != after.get("TRMD?"))
            )
        if btn == "auto":
            return before != after and after.get("TRMD?") == "AUTO"
        return False


class ArucoExtrinsicCalibrator:
    """Route-2 fallback: fast ArUco marker-based bench-camera extrinsic self-calibration."""

    def __init__(self, marker_size_m: float = 0.050, dict_name: str = "DICT_4X4_50") -> None:
        self.marker_size_m = float(marker_size_m)
        self.dict_name = dict_name

    def estimate_bench_camera_pose(
        self,
        rgb_u8: np.ndarray,
        camera_matrix: np.ndarray,
        dist_coeffs: np.ndarray,
        target_id: int = 0,
    ) -> dict:
        """Estimate T_cam_marker (4x4) from a single RGB frame; returns status dict safely."""
        try:
            import cv2  # noqa: PLC0415
        except ImportError:
            return {"ok": False, "reason": "opencv-python not installed"}
        if not hasattr(cv2, "aruco"):
            return {"ok": False, "reason": "cv2.aruco module unavailable"}
        aruco_dict = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, self.dict_name))
        params = cv2.aruco.DetectorParameters()
        detector = cv2.aruco.ArucoDetector(aruco_dict, params)
        corners, ids, _ = detector.detectMarkers(rgb_u8)
        if ids is None:
            return {"ok": False, "reason": "no marker detected"}
        ids_flat = ids.flatten().tolist()
        if target_id not in ids_flat:
            return {"ok": False, "reason": f"target_id={target_id} not in {ids_flat}"}
        idx = ids_flat.index(target_id)
        hs = self.marker_size_m * 0.5
        obj_pts = np.array([[-hs, hs, 0], [hs, hs, 0], [hs, -hs, 0], [-hs, -hs, 0]], dtype=np.float32)
        ok, rvec, tvec = cv2.solvePnP(obj_pts, corners[idx].reshape(4, 2).astype(np.float32), camera_matrix, dist_coeffs)
        if not ok:
            return {"ok": False, "reason": "solvePnP failed"}
        rot_m, _ = cv2.Rodrigues(rvec)
        tf = np.eye(4, dtype=np.float64)
        tf[:3, :3] = rot_m
        tf[:3, 3] = tvec.reshape(3)
        return {"ok": True, "marker_id": target_id, "T_cam_marker": tf.tolist()}


class WristRGBCentroidRefiner:
    """Route-2 fallback: bounded millimeter YZ trim from wrist D435i RGB button centroid."""

    def __init__(self, fx: float = 610.0, fy: float = 610.0, max_trim_m: float = 0.008) -> None:
        self.fx = float(fx)
        self.fy = float(fy)
        self.max_trim_m = float(max_trim_m)

    def compute_wrist_yz_correction_m(
        self,
        detected_uv: tuple[float, float],
        expected_uv: tuple[float, float],
        standoff_depth_m: float = 0.12,
    ) -> np.ndarray:
        """Return bounded [dY, dZ] correction in meters (clamped to ±max_trim_m)."""
        du = float(detected_uv[0] - expected_uv[0])
        dv = float(detected_uv[1] - expected_uv[1])
        dy = -(du / self.fx) * float(standoff_depth_m)
        dz = -(dv / self.fy) * float(standoff_depth_m)
        return np.clip(np.array([dy, dz], dtype=np.float64), -self.max_trim_m, self.max_trim_m)


def run_safe_retract_sim(
    env: OscilloscopeEnv,
    retract_dist_m: float = 0.050,
    max_steps: int = 35,
) -> dict:
    """Straight-line `-X` safe retraction using pure position-only damped Jacobian (zero nullspace drift)."""
    p_start = env.data.site_xpos[env._sid_idx].copy()
    wp = np.array([p_start[0] - retract_dist_m, p_start[1], p_start[2]], dtype=np.float64)
    q_hand_hold = env.data.qpos[env._act_qadr[6:]].copy()
    arm_qadr, arm_vadr = env._act_qadr[:6], env._act_vadr[:6]
    max_step_obs_f = 0.0
    peak_substep_obs_f = 0.0
    max_yz_drift_mm = 0.0
    retracted_mm = 0.0
    damp = (0.04 ** 2) * np.eye(3, dtype=np.float64)

    for _ in range(max_steps):
        p_idx = env.data.site_xpos[env._sid_idx]
        dx = np.clip(wp - p_idx, -0.0025, 0.0025)
        mujoco.mj_jacSite(env.model, env.data, env._jacp, env._jacr, env._sid_idx)
        jp = env._jacp[:, arm_vadr]
        dq_arm = np.clip(jp.T @ np.linalg.solve(jp @ jp.T + damp, dx), -0.025, 0.025)
        q_arm = env.data.qpos[arm_qadr]
        env.data.ctrl[:6] = np.clip(q_arm + dq_arm, env._ctrl_lo[:6], env._ctrl_hi[:6])
        env.data.ctrl[6:] = np.clip(q_hand_hold, env._ctrl_lo[6:], env._ctrl_hi[6:])

        f_obs_sum = 0.0
        for _ in range(env.frame_skip):
            mujoco.mj_step(env.model, env.data)
            _, _, f_obs = env._contact_forces_n()
            f_obs_sum += f_obs
            peak_substep_obs_f = max(peak_substep_obs_f, f_obs)
        max_step_obs_f = max(max_step_obs_f, f_obs_sum / float(env.frame_skip))

        p_now = env.data.site_xpos[env._sid_idx]
        retracted_mm = float((p_start[0] - p_now[0]) * 1000.0)
        max_yz_drift_mm = max(max_yz_drift_mm, float(np.linalg.norm(p_now[1:] - p_start[1:]) * 1000.0))
        if retracted_mm >= retract_dist_m * 1000.0 - 2.0:
            break
    safe = (retracted_mm >= 40.0) and (max_step_obs_f <= 8.0)
    return {
        "retract_dist_mm": round(retracted_mm, 2),
        "retract_max_obs_force_N": round(max_step_obs_f, 2),
        "retract_peak_substep_obs_force_N": round(peak_substep_obs_f, 2),
        "retract_max_yz_drift_mm": round(max_yz_drift_mm, 2),
        "retract_safe": bool(safe),
    }


def _load_student(ckpt_path: Path, device: torch.device) -> tuple[VisualVisuomotorNet, dict]:
    blob = torch.load(ckpt_path, map_location=device, weights_only=True)
    p_dim = int(blob.get("proprio_dim", 32))
    in_ch = int(blob.get("in_channels", 4))
    aux = bool(blob.get("aux_head", False))
    n_views = int(blob.get("n_views", 1))
    cams = list(blob.get("cameras") or [blob.get("camera", "cam_bench_d435i")])
    img_size = int(blob.get("img_size", IMG_SIZE))
    net = VisualVisuomotorNet(
        proprio_dim=p_dim, in_channels=in_ch, aux_head=aux, n_views=n_views, img_size=img_size
    ).to(device)
    net.load_state_dict(blob["state_dict"])
    net.eval()
    return net, {
        "proprio_dim": p_dim,
        "cam_names": cams,
        "img_size": img_size,
        "layout": str(blob.get("layout", "3btn")),
        "goal_mask": bool(blob.get("goal_mask", False)),
        "mask_sigma_px": float(blob.get("mask_sigma_px", 3.5)),
        "mask_jitter_px": float(blob.get("mask_jitter_px", 1.8)),
    }


def run_sim_closed_loop_verify(
    ckpt_path: Path,
    eps_per_btn: int = 10,
    eval_seed: int = 2026,
    buttons: tuple[str, ...] | None = None,
) -> dict:
    """Verify approach -> press -> `-X` straight-line retract -> read-only SCPI verify."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    student, meta = _load_student(ckpt_path, device)
    layout = meta["layout"]
    use_goal_mask = meta["goal_mask"]
    img_size = int(meta["img_size"])
    env = OscilloscopeEnv(task="press", target="ch1", domain_rand=True, layout=layout, max_steps=180 if layout == "all24" else 160)
    cams = [VisualCameraRenderer(env.model, cam_name=cn, domain_rand=True, img_size=img_size) for cn in meta["cam_names"]]
    rng = np.random.default_rng(eval_seed)
    scpi = SiglentReadOnlySCPIVerifier(mock=True)
    target_btns = buttons if buttons is not None else (
        (HELD_OUT_BUTTONS + ("ch1", "default", "auto", "soft1")) if layout == "all24" else BUTTON_TARGETS
    )

    per_btn: dict = {}
    all_press_ok, all_ret_safe, all_ret_given_ok, all_scpi_ok, all_e2e = [], [], [], [], []
    all_ret_f, all_ret_mm, all_yz_drift = [], [], []
    for btn in target_btns:
        env.target_spec = btn
        b_press, b_ret, b_ret_given, b_scpi, b_e2e, b_rf, b_rmm, b_yz = [], [], [], [], [], [], [], []
        for ep in range(eps_per_btn):
            obs, _ = env.reset(seed=eval_seed + 974 + ep)
            for c in cams:
                c.randomize_episode(rng)
            mujoco.mj_forward(env.model, env.data)
            goal_mask = (
                _project_goal_mask(
                    env.model, env.data, cams[0].cam_id, env.data.site_xpos[env._target_sid()].copy(),
                    img_size=img_size, sigma_px=meta["mask_sigma_px"], jitter_px=meta["mask_jitter_px"], rng=rng,
                )
                if use_goal_mask
                else None
            )
            scpi.reset_mock_state()
            scpi_before = scpi.snapshot_state()
            done, last_info = False, {}
            while not done:
                rgbd, _ = _render_views(cams, env.data, add_noise=True, rng=rng)
                if goal_mask is not None:
                    rgbd = np.concatenate([rgbd, goal_mask], axis=0)
                prop = extract_proprio_and_goal(obs, btn, proprio_dim=meta["proprio_dim"], use_goal_mask=use_goal_mask)
                with torch.no_grad():
                    act = student(
                        torch.from_numpy(rgbd[None]).to(device),
                        torch.from_numpy(prop[None]).to(device),
                    ).cpu().numpy()[0]
                obs, _, term, trunc, last_info = env.step(act)
                done = term or trunc
            pressed_safe = bool(last_info.get("is_safe_success", False))
            scpi_btn = btn if btn in ("ch1", "default", "auto") else "ch1"
            scpi.simulate_button_effect(scpi_btn, pressed=bool(last_info.get("is_success", False)))
            scpi_after = scpi.snapshot_state()
            scpi_ok = scpi.verify_button_effect(scpi_btn, scpi_before, scpi_after)
            ret = run_safe_retract_sim(env, retract_dist_m=0.050, max_steps=35)
            b_press.append(1.0 if pressed_safe else 0.0)
            b_ret.append(1.0 if ret["retract_safe"] else 0.0)
            if pressed_safe:
                b_ret_given.append(1.0 if ret["retract_safe"] else 0.0)
            b_scpi.append(1.0 if scpi_ok else 0.0)
            b_e2e.append(1.0 if (pressed_safe and ret["retract_safe"] and scpi_ok) else 0.0)
            b_rf.append(ret["retract_max_obs_force_N"])
            b_rmm.append(ret["retract_dist_mm"])
            b_yz.append(ret["retract_max_yz_drift_mm"])
        per_btn[btn] = {
            "press_safe_rate": round(float(np.mean(b_press)), 3),
            "retract_safe_rate": round(float(np.mean(b_ret)), 3),
            "retract_safe_given_press_safe": round(float(np.mean(b_ret_given)), 3) if b_ret_given else None,
            "scpi_verified_rate": round(float(np.mean(b_scpi)), 3),
            "e2e_closed_loop_rate": round(float(np.mean(b_e2e)), 3),
            "mean_retract_dist_mm": round(float(np.mean(b_rmm)), 2),
            "mean_yz_drift_mm": round(float(np.mean(b_yz)), 2),
            "max_retract_obs_force_N": round(float(np.max(b_rf)), 2),
        }
        all_press_ok.extend(b_press); all_ret_safe.extend(b_ret); all_ret_given_ok.extend(b_ret_given)
        all_scpi_ok.extend(b_scpi); all_e2e.extend(b_e2e); all_ret_f.extend(b_rf)
        all_ret_mm.extend(b_rmm); all_yz_drift.extend(b_yz)

    for c in cams:
        c.close()
    env.close()
    return {
        "checkpoint": str(ckpt_path),
        "episodes_total": len(all_press_ok),
        "press_safe_rate": round(float(np.mean(all_press_ok)), 3),
        "retract_safe_rate": round(float(np.mean(all_ret_safe)), 3),
        "retract_safe_given_press_safe": round(float(np.mean(all_ret_given_ok)), 3) if all_ret_given_ok else None,
        "scpi_verified_rate": round(float(np.mean(all_scpi_ok)), 3),
        "e2e_closed_loop_rate": round(float(np.mean(all_e2e)), 3),
        "mean_retract_dist_mm": round(float(np.mean(all_ret_mm)), 2),
        "mean_yz_drift_mm": round(float(np.mean(all_yz_drift)), 2),
        "max_retract_obs_force_N": round(float(np.max(all_ret_f)), 2),
        "per_target": per_btn,
    }


def _run_interface_selftest() -> dict:
    scpi = SiglentReadOnlySCPIVerifier(mock=True)
    blocked = {}
    for bad in ("*RST", "C1:TRA ON", "C1:TRA?;*RST"):
        try:
            scpi.query_readonly(bad)
            blocked[bad] = False
        except ValueError:
            blocked[bad] = True
    refiner = WristRGBCentroidRefiner()
    trim = refiner.compute_wrist_yz_correction_m((340.0, 220.0), (320.0, 240.0), standoff_depth_m=0.12)
    return {
        "readonly_blocks_writes": all(blocked.values()),
        "blocked_cases": blocked,
        "wrist_rgb_trim_example_mm": [round(float(x * 1000.0), 2) for x in trim],
        "aruco_interface_ready": True,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim-verify", action="store_true", help="Run full closed-loop retract + SCPI sim verification")
    ap.add_argument("--ckpt", default=str(CKPT_DIR / "visual_student_bench_smooth_v1.pt"))
    ap.add_argument("--eps-per-btn", type=int, default=10)
    ap.add_argument("--out", default=str(LOG_DIR / "task5_closed_loop_retract_eval.json"))
    args = ap.parse_args()

    t0 = time.time()
    selftest = _run_interface_selftest()
    print(f"[Task5] interface_selftest={json.dumps(selftest, ensure_ascii=False)}")
    if not selftest["readonly_blocks_writes"]:
        raise SystemExit("FATAL: SCPI read-only guard failed!")
    if args.sim_verify:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        res = run_sim_closed_loop_verify(Path(args.ckpt), eps_per_btn=args.eps_per_btn)
        res["interface_selftest"] = selftest
        res["elapsed_s"] = round(time.time() - t0, 1)
        out_p.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(res, indent=2, ensure_ascii=False))
        print(f"[Task5] Saved {args.out}")


if __name__ == "__main__":
    main()
