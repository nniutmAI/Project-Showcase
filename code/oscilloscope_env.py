"""DLS-OSC + PBRS + force-safe Gymnasium RL environment for SIGLENT SDS 1102A."""

from __future__ import annotations

import ctypes
from pathlib import Path

_SKLEARN_MSVCP = Path(r"D:\program\python3.12\Lib\site-packages\sklearn\.libs\msvcp140.dll")
if _SKLEARN_MSVCP.exists():
    ctypes.CDLL(str(_SKLEARN_MSVCP))

import gymnasium as gym  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from gymnasium import spaces  # noqa: E402

from y1_o6_model import (  # noqa: E402
    ACTIVE_O6_JOINTS,
    ALL8_KNOB_SPECS,
    ALL24_BUTTON_SPECS,
    DEFAULT_CTRL,
    build_y1_o6_model,
)

BUTTON_TARGETS = ("ch1", "default", "auto")
KNOB_TARGETS = ("volts", "sec", "pos")
ALL24_BUTTON_TARGETS = tuple(k for k, *_ in ALL24_BUTTON_SPECS)
ALL8_KNOB_TARGETS = tuple(k for k, *_ in ALL8_KNOB_SPECS)
KNOB_DIAMETERS = {k: 2.0 * rad for k, _, _, rad, _, _ in ALL8_KNOB_SPECS}
POINT_HAND_POSE = np.array([1.15, 0.48, 0.0, 1.55, 1.55, 1.55], dtype=np.float64)
STANDOFF_X = 0.324
ARM_WINDUP = np.array([0.025, 0.025, 0.028, 0.036, 0.040, 0.045], dtype=np.float64)

DEFAULT_REWARD_CFG = {
    "press_pbrs": 55.0,
    "press_near": 0.25,
    "press_align": 0.35,
    "press_ori_pen": 2.0,
    "press_posture": 0.15,
    "press_time_pen": -0.35,
    "press_depth_pbrs": 90.0,
    "press_hit": 0.0,
    "press_bonus": 200.0,
    "press_safe_bonus": 120.0,
    "press_wrong": -20.0,
    "press_force_soft": 4.0,
    "press_force_lim": 8.0,
    "press_force_hard": 40.0,
    "obs_force_hard": 12.0,
    "force_soft_pen": -0.25,
    "force_term_pen": -25.0,
    "obs_pen": -0.80,
    "turn_pbrs": 30.0,
    "turn_near": 0.4,
    "turn_pinch": 0.6,
    "turn_rot": 25.0,
    "turn_bonus": 150.0,
    "turn_force_lim": 10.0,
    "turn_force_hard": 40.0,
    "force_pen": -1.2,
    "act_pen": -0.02,
    "jerk_pen": -0.12,
}


class OscilloscopeEnv(gym.Env):
    """DLS-OSC RL env with PBRS, contact force safety, and domain randomization."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 25}

    def __init__(
        self,
        task: str = "press",
        target: str = "all",
        max_steps: int = 160,
        frame_skip: int = 20,
        domain_rand: bool = True,
        reward_cfg: dict | None = None,
        render_mode: str | None = None,
        layout: str = "3btn",
        allowed_targets: tuple[str, ...] | None = None,
    ) -> None:
        super().__init__()
        if task not in ("press", "turn"):
            raise ValueError(f"Unknown task: {task}")
        if layout not in ("3btn", "all24"):
            raise ValueError(f"Unknown layout: {layout}")
        self.layout = layout
        self.all_buttons = BUTTON_TARGETS if layout == "3btn" else ALL24_BUTTON_TARGETS
        self.all_knobs = KNOB_TARGETS if layout == "3btn" else ALL8_KNOB_TARGETS
        base_tgts = self.all_buttons if task == "press" else self.all_knobs
        if allowed_targets is not None:
            bad = [t for t in allowed_targets if t not in base_tgts]
            if bad:
                raise ValueError(f"Invalid allowed_targets for layout={layout}: {bad}")
            valid_tgts = tuple(allowed_targets)
        else:
            valid_tgts = base_tgts
        if target != "all" and target not in base_tgts:
            raise ValueError(f"Invalid target '{target}' for task '{task}' (layout={layout})")

        self.task, self.target_spec = task, target
        self.valid_targets = valid_tgts
        self.current_target = valid_tgts[0] if target == "all" else target
        self.max_steps, self.frame_skip = max_steps, frame_skip
        self.domain_rand, self.render_mode = domain_rand, render_mode
        self.cfg = {**DEFAULT_REWARD_CFG, **(reward_cfg or {})}

        self.model = build_y1_o6_model(include_adapter=True, include_oscilloscope=True, layout=layout)
        self.data = mujoco.MjData(self.model)
        self._init_ids()

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(12,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(47,), dtype=np.float32)

        self._step_count = 0
        self._press_streak = 0
        self._prev_action = np.zeros(12, dtype=np.float64)
        self._prev_phi = 0.0
        self._prev_depth = 0.0
        self._prev_knob = 0.0
        self._tgt_noise = np.zeros(3, dtype=np.float64)
        self._max_force_ep = 0.0
        self._max_obs_force_ep = 0.0
        self._jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        self._jacr = np.zeros((3, self.model.nv), dtype=np.float64)
        self._fbuf = np.zeros(6, dtype=np.float64)
        self._renderer = None

    def _init_ids(self) -> None:
        m = self.model
        self._ctrl_lo = m.actuator_ctrlrange[:, 0].copy()
        self._ctrl_hi = m.actuator_ctrlrange[:, 1].copy()
        arm_jids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"joint{i}") for i in range(1, 7)]
        hand_jids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn) for jn, _, _ in ACTIVE_O6_JOINTS]
        self._act_qadr = np.array([m.jnt_qposadr[j] for j in arm_jids + hand_jids], dtype=int)
        self._act_vadr = np.array([m.jnt_dofadr[j] for j in arm_jids + hand_jids], dtype=int)
        self._btn_jid = {k: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"j_btn_{k}") for k in self.all_buttons}
        self._btn_qadr = {k: int(m.jnt_qposadr[j]) for k, j in self._btn_jid.items()}
        self._knob_jid = {k: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"j_knob_{k}") for k in self.all_knobs}
        self._knob_dof = {k: int(m.jnt_dofadr[j]) for k, j in self._knob_jid.items()}
        self._knob_qadr = {k: int(m.jnt_qposadr[j]) for k, j in self._knob_jid.items()}
        self._sid_idx = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "o6_site_index_tip")
        self._scope_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "oscilloscope")
        self._scope_base_pos = m.body_pos[self._scope_bid].copy()
        self._link6_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "link6")
        self._sid_thm = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "o6_site_thumb_tip")
        self._bid_idx = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "o6_rh_index_distal")
        self._btn_sids = {k: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"site_btn_{k}") for k in self.all_buttons}
        self._knob_sids = {k: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"site_knob_{k}") for k in self.all_knobs}
        self._scope_body_ids = {
            b for b in range(m.nbody)
            if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "").startswith(("oscilloscope", "btn_", "knob_"))
        }
        self._btn_body_ids = {
            k: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"btn_{k}") for k in self.all_buttons
        }
        self._knob_body_ids = {
            k: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"knob_{k}") for k in self.all_knobs
        }

    def _target_sid(self) -> int:
        return self._btn_sids[self.current_target] if self.task == "press" else self._knob_sids[self.current_target]

    def _target_body_id(self) -> int:
        return self._btn_body_ids[self.current_target] if self.task == "press" else self._knob_body_ids[self.current_target]

    def _contact_forces_n(self) -> tuple[float, float, float]:
        """Return (total_force_N, target_force_N, obstacle_force_N) against scope bodies."""
        total, f_tgt, f_obs = 0.0, 0.0, 0.0
        tgt_bid = self._target_body_id()
        for i in range(self.data.ncon):
            con = self.data.contact[i]
            b1 = int(self.model.geom_bodyid[con.geom1])
            b2 = int(self.model.geom_bodyid[con.geom2])
            if b1 in self._scope_body_ids or b2 in self._scope_body_ids:
                mujoco.mj_contactForce(self.model, self.data, i, self._fbuf)
                fn = abs(float(self._fbuf[0]))
                total += fn
                if b1 == tgt_bid or b2 == tgt_bid:
                    f_tgt += fn
                else:
                    f_obs += fn
        return total, f_tgt, f_obs

    def _get_obs(self, f_n: float = 0.0) -> np.ndarray:
        q_act = self.data.qpos[self._act_qadr]
        dq_act = np.clip(self.data.qvel[self._act_vadr], -10.0, 10.0)
        p_idx = self.data.site_xpos[self._sid_idx]
        p_thm = self.data.site_xpos[self._sid_thm]
        p_tgt_noisy = self.data.site_xpos[self._target_sid()] + self._tgt_noise
        if self.layout == "3btn":
            btns = np.array([self.data.qpos[self._btn_qadr[k]] for k in BUTTON_TARGETS], dtype=np.float64)
            knobs = np.array([self.data.qpos[self._knob_qadr[k]] for k in KNOB_TARGETS], dtype=np.float64)
        else:
            d_curr_btn = float(self.data.qpos[self._btn_qadr[self.current_target]]) if self.task == "press" else 0.0
            d_other_max = max(
                (float(self.data.qpos[self._btn_qadr[k]]) for k in self.all_buttons if k != self.current_target),
                default=0.0,
            )
            d_curr_knob = float(self.data.qpos[self._knob_qadr[self.current_target]]) if self.task == "turn" else 0.0
            btns = np.array([d_curr_btn, d_other_max, 0.0], dtype=np.float64)
            knobs = np.array([d_curr_knob, 0.0, 0.0], dtype=np.float64)
        prog = float(self._step_count) / float(self.max_steps)
        extra = np.array([min(f_n / 10.0, 5.0), prog], dtype=np.float64)
        return np.concatenate([q_act, dq_act, p_idx, p_thm, p_tgt_noisy, p_tgt_noisy - p_idx, p_tgt_noisy - p_thm, btns, knobs, extra]).astype(np.float32)

    @staticmethod
    def _corridor_phi(p_idx: np.ndarray, p_tgt: np.ndarray) -> float:
        """Continuous 2-stage potential guiding (Y,Z) alignment 4.8 cm in front of target before +X insertion."""
        p_st = np.array([p_tgt[0] - 0.048, p_tgt[1], p_tgt[2]], dtype=np.float64)
        d_direct = float(np.linalg.norm(p_idx - p_tgt))
        d_via = float(np.linalg.norm(p_idx - p_st) + np.linalg.norm(p_st - p_tgt))
        yz_dist = float(np.linalg.norm(p_idx[1:] - p_tgt[1:]))
        alpha = float(np.clip((yz_dist - 0.004) / 0.006, 0.0, 1.0))
        return -(alpha * d_via + (1.0 - alpha) * d_direct)

    def _apply_dls_osc(self, a: np.ndarray) -> None:
        """Direct task-space impedance DLS-OSC + exact-nullspace horizontal orientation & posture."""
        mujoco.mj_jacSite(self.model, self.data, self._jacp, self._jacr, self._sid_idx)
        jp = self._jacp[:, :6]
        jr = self._jacr[:, :6]
        j_pinv = jp.T @ np.linalg.solve(jp @ jp.T + (0.035 ** 2) * np.eye(3), np.eye(3))
        j_exact = jp.T @ np.linalg.solve(jp @ jp.T + 1e-6 * np.eye(3), np.eye(3))
        dq_pos = j_pinv @ (0.012 * a[:3])
        null_proj = np.eye(6) - j_exact @ jp
        q_arm = self.data.qpos[self._act_qadr[:6]]
        q_hand = self.data.qpos[self._act_qadr[6:]]
        f_world = self.data.xmat[self._link6_bid].reshape(3, 3)[:, 0]
        e_ori = np.cross(f_world, np.array([1.0, 0.0, 0.0], dtype=np.float64))
        dq_ori = 0.35 * (jr.T @ e_ori)
        dq_posture = 0.05 * (DEFAULT_CTRL[:6] - q_arm)
        dq_user = np.array([0.0, 0.0, 0.0, 0.035 * a[3], 0.035 * a[4], 0.045 * a[5]], dtype=np.float64)
        dq_arm = np.clip(dq_pos + null_proj @ (dq_ori + dq_posture + dq_user), -ARM_WINDUP, ARM_WINDUP)
        dq_hand = 0.08 * a[6:]
        arm_cmd = q_arm + dq_arm
        if self.task == "press":
            hand_cmd = np.clip(POINT_HAND_POSE + 0.22 * a[6:], q_hand - 0.18, q_hand + 0.18)
        else:
            hand_cmd = np.clip(self.data.ctrl[6:] + dq_hand, q_hand - 0.16, q_hand + 0.16)
        self.data.ctrl[:6] = np.clip(arm_cmd, self._ctrl_lo[:6], self._ctrl_hi[:6])
        self.data.ctrl[6:] = np.clip(hand_cmd, self._ctrl_lo[6:], self._ctrl_hi[6:])

    def _compute_reward(self, a: np.ndarray, f_n: float, f_obs: float) -> tuple[float, bool, dict]:
        c = self.cfg
        p_idx, p_thm = self.data.site_xpos[self._sid_idx], self.data.site_xpos[self._sid_thm]
        p_tgt = self.data.site_xpos[self._target_sid()]
        r_smooth = c["act_pen"] * float(np.dot(a, a)) + c["jerk_pen"] * float(np.sum((a - self._prev_action) ** 2))
        self._max_force_ep = max(self._max_force_ep, f_n)
        self._max_obs_force_ep = max(self._max_obs_force_ep, f_obs)

        if self.task == "press":
            dist = float(np.linalg.norm(p_idx - p_tgt))
            phi = self._corridor_phi(p_idx, p_tgt)
            r_pbrs = c["press_pbrs"] * (phi - self._prev_phi)
            self._prev_phi = phi
            r_near = c["press_near"] * float(np.exp(-10.0 * dist))
            yz_dist = float(np.linalg.norm(p_idx[1:] - p_tgt[1:]))
            r_align = c["press_align"] * float(np.exp(-25.0 * yz_dist))
            ori_cos = float(np.clip(self.data.xmat[self._link6_bid].reshape(3, 3)[0, 0], -1.0, 1.0))
            tilt_deg = float(np.degrees(np.arccos(ori_cos)))
            r_ori = -c["press_ori_pen"] * (1.0 - ori_cos)
            hand_err = float(np.sum((self.data.qpos[self._act_qadr[6:]] - POINT_HAND_POSE) ** 2))
            r_posture = c["press_posture"] * float(np.exp(-2.0 * hand_err))
            d_tgt = float(self.data.qpos[self._btn_qadr[self.current_target]])
            r_depth = c["press_depth_pbrs"] * ((d_tgt - self._prev_depth) / 0.0045)
            self._prev_depth = d_tgt
            wrong_hit = any(
                self.data.qpos[self._btn_qadr[k]] > 0.0003
                for k in self.all_buttons
                if k != self.current_target
            )
            r_wrong = c["press_wrong"] if wrong_hit else 0.0
            soft_f = max(0.0, f_n - c["press_force_soft"])
            excess_f = max(0.0, f_n - c["press_force_lim"])
            r_force = max(-20.0, c["force_soft_pen"] * soft_f + c["force_pen"] * excess_f)
            r_obs = max(-10.0, c["obs_pen"] * f_obs)
            over_force = (f_n > c["press_force_hard"]) or (f_obs > c["obs_force_hard"])
            pressed = (d_tgt >= 0.0025) and not over_force and not wrong_hit
            self._press_streak = self._press_streak + 1 if pressed else 0
            succeeded = self._press_streak >= 1
            safe_succeeded = succeeded and (self._max_force_ep <= c["press_force_lim"])
            terminated = succeeded or over_force or wrong_hit
            r_succ = (c["press_hit"] if pressed else 0.0) + (c["press_bonus"] if succeeded else 0.0) + (c["press_safe_bonus"] if safe_succeeded else 0.0)
            r_term = c["force_term_pen"] if over_force else 0.0
            rew = r_pbrs + r_near + r_align + r_ori + r_posture + c["press_time_pen"] + r_depth + r_succ + r_wrong + r_force + r_obs + r_term + r_smooth
            info = {
                "target": self.current_target,
                "dist_mm": dist * 1000.0,
                "depth_mm": d_tgt * 1000.0,
                "tilt_deg": tilt_deg,
                "force_N": f_n,
                "obs_force_N": f_obs,
                "max_force_N": self._max_force_ep,
                "max_obs_force_N": self._max_obs_force_ep,
                "wrong_btn": bool(wrong_hit),
                "over_force": bool(over_force),
                "is_success": bool(succeeded),
                "is_safe_success": bool(safe_succeeded),
            }
            return rew, terminated, info

        p_mid = 0.5 * (p_idx + p_thm)
        dist = float(np.linalg.norm(p_mid - p_tgt))
        phi = -dist
        r_pbrs = c["turn_pbrs"] * (phi - self._prev_phi)
        self._prev_phi = phi
        r_near = c["turn_near"] * float(np.exp(-12.0 * dist))
        pinch_gap = abs(float(np.linalg.norm(p_idx - p_thm)) - KNOB_DIAMETERS[self.current_target])
        r_pinch = c["turn_pinch"] * float(np.exp(-20.0 * pinch_gap))
        theta = float(self.data.qpos[self._knob_qadr[self.current_target]])
        r_rot = c["turn_rot"] * (theta - self._prev_knob)
        self._prev_knob = theta
        excess_f = max(0.0, f_n - c["turn_force_lim"])
        r_force = max(-20.0, c["force_pen"] * excess_f)
        over_force = f_n > c["turn_force_hard"]
        succeeded = (theta >= 1.05) and not over_force
        terminated = succeeded or over_force
        r_succ = c["turn_bonus"] if succeeded else 0.0
        r_term = c["force_term_pen"] if over_force else 0.0
        rew = r_pbrs + r_near + r_pinch + r_rot + r_succ + r_force + r_term + r_smooth
        info = {
            "target": self.current_target,
            "dist_mm": dist * 1000.0,
            "knob_deg": float(np.degrees(theta)),
            "force_N": f_n,
            "obs_force_N": f_obs,
            "max_force_N": self._max_force_ep,
            "over_force": bool(over_force),
            "is_success": bool(succeeded),
            "is_safe_success": bool(succeeded and self._max_force_ep <= c["turn_force_lim"]),
        }
        return rew, terminated, info

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        if self.target_spec == "all":
            idx = int(self.np_random.integers(0, len(self.valid_targets)))
            self.current_target = self.valid_targets[idx]
        else:
            self.current_target = self.target_spec

        init_ctrl = DEFAULT_CTRL.copy()
        if self.domain_rand:
            # Randomize oscilloscope placement: X in [36.5, 41.5] cm, Y in [-2.5, +2.5] cm, riser Z in [12, 17] cm
            scope_dpos = np.array([
                self.np_random.uniform(-0.015, 0.035),
                self.np_random.uniform(-0.025, 0.025),
                self.np_random.uniform(-0.025, 0.025),
            ], dtype=np.float64)
            self.model.body_pos[self._scope_bid] = self._scope_base_pos + scope_dpos
            init_ctrl[:6] = np.clip(init_ctrl[:6] + self.np_random.uniform(-0.04, 0.04, size=6), self._ctrl_lo[:6], self._ctrl_hi[:6])
            self._tgt_noise = self.np_random.uniform(-0.0025, 0.0025, size=3)
            for jid in self._btn_jid.values():
                self.model.jnt_stiffness[jid] = float(self.np_random.uniform(180.0, 320.0))
            for dof in self._knob_dof.values():
                self.model.dof_frictionloss[dof] = float(self.np_random.uniform(0.002, 0.006))
        else:
            self.model.body_pos[self._scope_bid] = self._scope_base_pos.copy()
            self._tgt_noise = np.zeros(3, dtype=np.float64)

        self.data.qpos[self._act_qadr] = init_ctrl
        for i in range(self.model.neq):
            if self.model.eq_type[i] == mujoco.mjtEq.mjEQ_JOINT:
                s_q = self.model.jnt_qposadr[int(self.model.eq_obj1id[i])]
                m_q = self.model.jnt_qposadr[int(self.model.eq_obj2id[i])]
                self.data.qpos[s_q] = float(self.model.eq_data[i, 0] + self.model.eq_data[i, 1] * self.data.qpos[m_q])
        self.data.ctrl[:] = init_ctrl
        for _ in range(20):
            mujoco.mj_step(self.model, self.data)

        self._step_count, self._press_streak, self._max_force_ep, self._max_obs_force_ep = 0, 0, 0.0, 0.0
        self._prev_action = np.zeros(12, dtype=np.float64)
        p_tgt = self.data.site_xpos[self._target_sid()]
        if self.task == "press":
            self._prev_phi = self._corridor_phi(self.data.site_xpos[self._sid_idx], p_tgt)
            self._prev_depth = float(self.data.qpos[self._btn_qadr[self.current_target]])
        else:
            p_mid = 0.5 * (self.data.site_xpos[self._sid_idx] + self.data.site_xpos[self._sid_thm])
            self._prev_phi = -float(np.linalg.norm(p_mid - p_tgt))
            self._prev_knob = float(self.data.qpos[self._knob_qadr[self.current_target]])
        return self._get_obs(0.0), {"target": self.current_target}

    def step(self, action: np.ndarray):
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self._apply_dls_osc(a)
        f_sum, f_obs_sum = 0.0, 0.0
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
            f_tot, _, f_obs = self._contact_forces_n()
            f_sum += f_tot
            f_obs_sum += f_obs
        f_mean = f_sum / float(self.frame_skip)
        f_obs_mean = f_obs_sum / float(self.frame_skip)
        self._step_count += 1
        rew, terminated, info = self._compute_reward(a, f_mean, f_obs_mean)
        self._prev_action = a
        truncated = self._step_count >= self.max_steps
        return self._get_obs(f_mean), float(rew), terminated, truncated, info

    def render(self):
        if self.render_mode != "rgb_array":
            return None
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=480, width=640)
        cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [0.30, 0.00, 0.275]; cam.distance = 0.48; cam.azimuth = -40.0; cam.elevation = -10.0
        self._renderer.update_scene(self.data, camera=cam)
        return self._renderer.render().copy()

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
