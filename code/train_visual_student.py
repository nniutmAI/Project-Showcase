"""End-to-end RGB-D visuomotor policy training via Spatial-Softmax CNN + Online DAgger.

Trains a GPU-accelerated (`cuda`) visual student policy that takes ONLY:
  1. Virtual/real D435i RGB-D image (4 x 128 x 128: RGB + normalized metric depth)
  2. Onboard robot proprioception (26-D: 12 joint pos, 12 joint vel, filtered force, phase)
  3. Target button one-hot command (3-D: ch1 / default / auto)
with ZERO privileged 3D target coordinates, supervised online by the force-safe RL teacher.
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
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

from oscilloscope_env import ALL24_BUTTON_TARGETS, BUTTON_TARGETS, OscilloscopeEnv, STANDOFF_X  # noqa: E402
from y1_o6_model import HARD_GAP_BUTTONS, HELD_OUT_BUTTONS  # noqa: E402

LAB_DIR = Path(__file__).resolve().parent
CKPT_DIR = LAB_DIR / "checkpoints"
LOG_DIR = LAB_DIR / "logs"
IMG_SIZE = 128
DEPTH_NEAR_M = 0.08
DEPTH_FAR_M = 0.65
BENCH_DEPTH_NEAR_M = 0.25   # Orbbec Gemini Max (Yahboom edition) min valid depth
BENCH_DEPTH_FAR_M = 0.85    # Third-person bench camera normalization upper bound


def preprocess_rgbd_frame(
    rgb_u8: np.ndarray,
    depth_m: np.ndarray,
    add_noise: bool = False,
    rng=None,
    cam_name: str = "cam_wrist_d435i",
    robust_noise: bool = False,
    depth_bias_m: float = 0.0,
) -> np.ndarray:
    """Convert raw HxWx3 uint8 RGB + HxW metric depth (m) into 4x128x128 float32 tensor in [0, 1]."""
    if cam_name == "cam_bench_d435i":
        d_near, d_far, d_blind = BENCH_DEPTH_NEAR_M, BENCH_DEPTH_FAR_M, BENCH_DEPTH_NEAR_M
    else:
        d_near, d_far, d_blind = DEPTH_NEAR_M, DEPTH_FAR_M, 0.095
    rgb = rgb_u8.astype(np.float32) / 255.0
    if add_noise and robust_noise and rng is not None:
        gain = float(rng.uniform(0.80, 1.20))
        bias = float(rng.uniform(-0.06, 0.06))
        rgb = np.clip(rgb * gain + bias + rng.normal(0.0, 0.02, size=rgb.shape).astype(np.float32), 0.0, 1.0)
        dep_m = depth_m.astype(np.float32) + float(depth_bias_m) + rng.normal(0.0, 0.003, size=depth_m.shape).astype(np.float32)
        dep = np.clip((dep_m - d_near) / (d_far - d_near), 0.0, 1.0)
        dep[depth_m < d_blind] = 0.0
        dep[rng.random(depth_m.shape) < 0.05] = 0.0  # 5% random structured-light dropout holes
    else:
        dep = np.clip((depth_m.astype(np.float32) - d_near) / (d_far - d_near), 0.0, 1.0)
        if add_noise and rng is not None:
            gain = float(rng.uniform(0.88, 1.12))
            bias = float(rng.uniform(-0.05, 0.05))
            rgb = np.clip(rgb * gain + bias + rng.normal(0.0, 0.015, size=rgb.shape).astype(np.float32), 0.0, 1.0)
            dep = np.clip(dep + rng.normal(0.0, 0.006, size=dep.shape).astype(np.float32), 0.0, 1.0)
        dep[depth_m < d_blind] = 0.0  # Hardware near-range blind zone (0.095 m D435i wrist / 0.25 m Gemini Max bench)
    rgbd = np.concatenate([rgb, dep[..., None]], axis=-1)
    return np.transpose(rgbd, (2, 0, 1)).astype(np.float32)


def _project_goal_mask(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    cam_id: int,
    p_world: np.ndarray,
    img_size: int = IMG_SIZE,
    sigma_px: float = 3.5,
    jitter_px: float = 1.8,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Project 3D world point to a static Frame-0 Gaussian GoalMask (1, H, W) in [0, 1]."""
    cam_pos = data.cam_xpos[cam_id]
    cam_mat = data.cam_xmat[cam_id].reshape(3, 3)
    p_cam = cam_mat.T @ (p_world - cam_pos)
    z_depth = max(float(-p_cam[2]), 1e-6)
    fovy = math.radians(float(model.cam_fovy[cam_id]))
    fy = (img_size * 0.5) / math.tan(fovy * 0.5)
    u = img_size * 0.5 + fy * (float(p_cam[0]) / z_depth)
    v = img_size * 0.5 - fy * (float(p_cam[1]) / z_depth)
    if jitter_px > 0.0 and rng is not None:
        u += float(rng.uniform(-jitter_px, jitter_px))
        v += float(rng.uniform(-jitter_px, jitter_px))
    u = float(np.clip(u, 0.0, img_size - 1.0))
    v = float(np.clip(v, 0.0, img_size - 1.0))
    yy, xx = np.mgrid[0:img_size, 0:img_size].astype(np.float32)
    mask = np.exp(-((xx - u) ** 2 + (yy - v) ** 2) / (2.0 * (sigma_px ** 2)))
    return mask[None, ...].astype(np.float32)


def extract_proprio_and_goal(
    obs_47: np.ndarray,
    target_name: str,
    proprio_dim: int = 32,
    use_goal_mask: bool = False,
) -> np.ndarray:
    """Extract pure onboard proprioception (no 3D target coords).

    When use_goal_mask=True, returns 29-D [q_dq(24), p_idx_fk(3), force_and_phase(2)] with ZERO button one-hot.
    """
    q_dq = obs_47[:24]
    force_and_phase = obs_47[45:47]
    if use_goal_mask or proprio_dim == 29:
        p_idx_fk = obs_47[24:27]
        return np.concatenate([q_dq, p_idx_fk, force_and_phase]).astype(np.float32)
    goal = np.zeros(len(BUTTON_TARGETS), dtype=np.float32)
    goal[BUTTON_TARGETS.index(target_name)] = 1.0
    if proprio_dim >= 32:
        p_idx_fk = obs_47[24:27]
        return np.concatenate([q_dq, p_idx_fk, force_and_phase, goal]).astype(np.float32)
    return np.concatenate([q_dq, force_and_phase, goal]).astype(np.float32)


class SpatialSoftmax2D(nn.Module):
    """Differentiable 2D Spatial Softmax extracting sub-pixel (x, y) keypoints per feature channel."""

    def __init__(self, height: int, width: int, temperature: float = 1.0) -> None:
        super().__init__()
        pos_x, pos_y = np.meshgrid(np.linspace(-1.0, 1.0, width), np.linspace(-1.0, 1.0, height))
        self.register_buffer("pos_x", torch.from_numpy(pos_x.reshape(-1).astype(np.float32)))
        self.register_buffer("pos_y", torch.from_numpy(pos_y.reshape(-1).astype(np.float32)))
        self.log_temp = nn.Parameter(torch.tensor(float(np.log(temperature)), dtype=torch.float32))

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        b, c, h, w = feat.shape
        temp = torch.exp(self.log_temp).clamp(0.05, 5.0)
        prob = F.softmax(feat.reshape(b, c, h * w) / temp, dim=-1)
        exp_x = torch.sum(prob * self.pos_x, dim=-1)
        exp_y = torch.sum(prob * self.pos_y, dim=-1)
        return torch.cat([exp_x, exp_y], dim=-1)


def _make_conv_backbone(in_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, 32, kernel_size=5, stride=2, padding=2),
        nn.GroupNorm(8, 32),
        nn.SiLU(),
        nn.Conv2d(32, 48, kernel_size=3, stride=2, padding=1),
        nn.GroupNorm(8, 48),
        nn.SiLU(),
        nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1),
        nn.GroupNorm(8, 64),
        nn.SiLU(),
        nn.Conv2d(64, 48, kernel_size=3, stride=1, padding=1),
        nn.GroupNorm(8, 48),
        nn.SiLU(),
    )


class VisualVisuomotorNet(nn.Module):
    """Single- or multi-view RGB-D Spatial-Softmax CNN + proprioception/FK/goal visuomotor policy."""

    def __init__(
        self,
        proprio_dim: int = 32,
        action_dim: int = 12,
        in_channels: int = 4,
        aux_head: bool = False,
        n_views: int = 1,
        img_size: int = IMG_SIZE,
    ) -> None:
        super().__init__()
        self.n_views = n_views
        self.img_size = int(img_size)
        self.use_gm_centroid = (n_views == 1 and in_channels == 5)
        if n_views == 1:
            self.conv = _make_conv_backbone(in_channels)
            self.spatial_sm = SpatialSoftmax2D(self.img_size // 8, self.img_size // 8, temperature=0.5)
        else:
            self.convs = nn.ModuleList([_make_conv_backbone(4) for _ in range(n_views)])
            self.spatial_sms = nn.ModuleList(
                [SpatialSoftmax2D(self.img_size // 8, self.img_size // 8, temperature=0.5) for _ in range(n_views)]
            )
        if self.use_gm_centroid:
            gx, gy = np.meshgrid(np.linspace(-1.0, 1.0, self.img_size), np.linspace(-1.0, 1.0, self.img_size))
            self.register_buffer("_gm_x", torch.from_numpy(gx.astype(np.float32)))
            self.register_buffer("_gm_y", torch.from_numpy(gy.astype(np.float32)))
        self.proprio_enc = nn.Sequential(
            nn.Linear(proprio_dim, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Linear(96, 96),
            nn.SiLU(),
        )
        feat_dim = 144 * n_views + 96 + (2 if self.use_gm_centroid else 0)
        self.head = nn.Sequential(
            nn.Linear(feat_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.SiLU(),
            nn.Linear(256, action_dim),
            nn.Tanh(),
        )
        self.aux = (
            nn.Sequential(nn.Linear(feat_dim, 128), nn.SiLU(), nn.Linear(128, 3))
            if aux_head
            else None
        )

    def forward(self, rgbd: torch.Tensor, proprio_goal: torch.Tensor, return_aux: bool = False):
        if self.n_views == 1:
            feat = self.conv(rgbd)
            vis_parts = [self.spatial_sm(feat), feat.mean(dim=(-2, -1))]
            if self.use_gm_centroid:
                m = rgbd[:, 4].clamp_min(0.0)
                w = m / (m.sum(dim=(-2, -1), keepdim=True) + 1e-6)
                gm_u = (w * self._gm_x).sum(dim=(-2, -1))
                gm_v = (w * self._gm_y).sum(dim=(-2, -1))
                vis_parts.append(torch.stack([gm_u, gm_v], dim=-1))
        else:
            vis_parts = []
            for i in range(self.n_views):
                f_i = self.convs[i](rgbd[:, i * 4 : (i + 1) * 4])
                vis_parts.append(self.spatial_sms[i](f_i))
                vis_parts.append(f_i.mean(dim=(-2, -1)))
        p_emb = self.proprio_enc(proprio_goal)
        z = torch.cat([*vis_parts, p_emb], dim=-1)
        act = self.head(z)
        if return_aux and self.aux is not None:
            return act, self.aux(z)
        return act


class VisualCameraRenderer:
    """Renders 128x128 RGB-D from virtual D435i with episode-level camera & lighting DR."""

    def __init__(
        self,
        model: mujoco.MjModel,
        cam_name: str = "cam_bench_d435i",
        domain_rand: bool = True,
        robust_dr: bool = False,
        robust_pos_m: float = 0.05,
        robust_rot_deg: float = 8.0,
        robust_fovy_deg: float = 2.0,
        img_size: int = IMG_SIZE,
    ) -> None:
        self.model = model
        self.cam_name = cam_name
        self.img_size = int(img_size)
        self.cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
        self.domain_rand = domain_rand
        self.robust_dr = robust_dr
        self.robust_pos_m = float(robust_pos_m)
        self.robust_rot_deg = float(robust_rot_deg)
        self.robust_fovy_deg = float(robust_fovy_deg)
        self._base_pos = model.cam_pos[self.cam_id].copy()
        self._base_quat = model.cam_quat[self.cam_id].copy()
        self._base_fovy = float(model.cam_fovy[self.cam_id])
        self._base_amb = model.vis.headlight.ambient.copy()
        self._depth_bias_m = 0.0
        self._rgb_r = mujoco.Renderer(model, height=self.img_size, width=self.img_size)
        self._dep_r = mujoco.Renderer(model, height=self.img_size, width=self.img_size)
        self._dep_r.enable_depth_rendering()

    def randomize_episode(self, rng: np.random.Generator) -> None:
        if not self.domain_rand:
            self._depth_bias_m = 0.0
            return
        if self.robust_dr and self.cam_name == "cam_bench_d435i":
            self.model.cam_pos[self.cam_id] = self._base_pos + rng.uniform(-self.robust_pos_m, self.robust_pos_m, size=3)
            axis = rng.normal(size=3)
            axis /= max(float(np.linalg.norm(axis)), 1e-8)
            ang = float(np.radians(rng.uniform(-self.robust_rot_deg, self.robust_rot_deg)))
            dq = np.array([np.cos(0.5 * ang), *(axis * np.sin(0.5 * ang))], dtype=np.float64)
            q_out = np.zeros(4, dtype=np.float64)
            mujoco.mju_mulQuat(q_out, self._base_quat, dq)
            self.model.cam_quat[self.cam_id] = q_out
            self.model.cam_fovy[self.cam_id] = self._base_fovy + float(rng.uniform(-self.robust_fovy_deg, self.robust_fovy_deg))
            self.model.vis.headlight.ambient[:] = np.clip(self._base_amb * float(rng.uniform(0.75, 1.25)), 0.15, 0.75)
            self._depth_bias_m = float(rng.uniform(-0.004, 0.004))
            return
        pos_lim = 0.001 if self.cam_name == "cam_wrist_d435i" else 0.005
        rot_lim = 0.003 if self.cam_name == "cam_wrist_d435i" else 0.012
        self.model.cam_pos[self.cam_id] = self._base_pos + rng.uniform(-pos_lim, pos_lim, size=3)
        dq = np.array([1.0, *rng.uniform(-rot_lim, rot_lim, size=3)], dtype=np.float64)
        dq /= np.linalg.norm(dq)
        q_out = np.zeros(4, dtype=np.float64)
        mujoco.mju_mulQuat(q_out, self._base_quat, dq)
        self.model.cam_quat[self.cam_id] = q_out
        self.model.cam_fovy[self.cam_id] = self._base_fovy
        self.model.vis.headlight.ambient[:] = np.clip(self._base_amb * float(rng.uniform(0.85, 1.15)), 0.15, 0.75)
        self._depth_bias_m = 0.0

    def render_rgbd(self, data: mujoco.MjData, add_noise: bool, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        self._rgb_r.update_scene(data, camera=self.cam_name)
        rgb = self._rgb_r.render().copy()
        self._dep_r.update_scene(data, camera=self.cam_name)
        dep = self._dep_r.render().copy()
        return (
            preprocess_rgbd_frame(
                rgb,
                dep,
                add_noise=add_noise,
                rng=rng,
                cam_name=self.cam_name,
                robust_noise=self.robust_dr,
                depth_bias_m=self._depth_bias_m,
            ),
            rgb,
        )

    def close(self) -> None:
        self._rgb_r.close()
        self._dep_r.close()


def _random_shift_4px(rgbd: torch.Tensor, pad: int = 4) -> torch.Tensor:
    """DrQ-v2 random +-pad px spatial translation augmentation on GPU batch."""
    if pad <= 0:
        return rgbd
    b, c, h, w = rgbd.shape
    padded = F.pad(rgbd, (pad, pad, pad, pad), mode="replicate")
    eps = 2.0 / float(h + 2 * pad)
    arange = torch.linspace(-1.0 + eps, 1.0 - eps, h + 2 * pad, device=rgbd.device, dtype=rgbd.dtype)[:h]
    grid_y, grid_x = torch.meshgrid(arange, arange, indexing="ij")
    base_grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0).repeat(b, 1, 1, 1)
    shift = torch.randint(0, 2 * pad + 1, (b, 1, 1, 2), device=rgbd.device, dtype=rgbd.dtype) * eps
    return F.grid_sample(padded, base_grid + shift, padding_mode="zeros", align_corners=False)


def _teacher_action(
    teacher_ppo,
    obs_47: np.ndarray,
    env: OscilloscopeEnv | None = None,
    expert_state: dict | None = None,
    teacher_yz_m: float = 0.0025,
    closed_yaw: bool = False,
    teacher_dx_m: float = 0.010,
) -> np.ndarray:
    if teacher_ppo is not None:
        act, _ = teacher_ppo.predict(obs_47, deterministic=True)
        return np.asarray(act, dtype=np.float32)
    if env is not None and env.layout == "all24":
        p_idx = env.data.site_xpos[env._sid_idx]
        p_tgt = env.data.site_xpos[env._target_sid()]
        x_safe = min(0.305, float(p_tgt[0]) - 0.058)
        yz_err = float(np.linalg.norm(p_idx[1:] - p_tgt[1:]))
        alpha = float(np.clip((yz_err - teacher_yz_m) / 0.006, 0.0, 1.0))
        dx = 0.008 if closed_yaw else float(teacher_dx_m)
        wp_x = alpha * x_safe + (1.0 - alpha) * (float(p_tgt[0]) + dx)
        vx_lim = (0.22 if closed_yaw else 0.25) + 0.20 * alpha
        a = np.zeros(12, dtype=np.float32)
        a[0] = float(np.clip((wp_x - p_idx[0]) / 0.014, -vx_lim, vx_lim))
        a[1:3] = np.clip((p_tgt[1:3] - p_idx[1:3]) / 0.008, -0.50, 0.50)
        if closed_yaw:
            R = env.data.site_xmat[env._sid_idx].reshape(3, 3)
            fwd = R[:, 2]
            cur_yaw = float(np.arctan2(fwd[1], max(fwd[0], 1e-4)))
            tgt_yaw = float(np.clip(-14.0 * (float(p_tgt[1]) - 0.005), -0.30, 0.16))
            a[5] = float(np.clip((tgt_yaw - cur_yaw) * 2.5, -0.45, 0.45))
        return a
    p_idx, p_tgt = obs_47[24:27], obs_47[30:33]
    yz_err = float(np.linalg.norm(p_idx[1:] - p_tgt[1:]))
    a = np.zeros(12, dtype=np.float32)
    if p_idx[0] < 0.342 and yz_err > 0.003:
        wp = np.array([STANDOFF_X, p_tgt[1], p_tgt[2]], dtype=np.float32)
        a[:3] = np.clip((wp - p_idx) / 0.010, -0.85, 0.85)
    else:
        wp = np.array([p_tgt[0] + 0.0060, p_tgt[1], p_tgt[2]], dtype=np.float32)
        a[:3] = np.clip((wp - p_idx) / 0.010, -0.85, 0.85)
        a[0] = float(np.clip(a[0], -0.35, 0.35))
    return a


class _VisualDataset(Dataset):
    """Memory-efficient float16 dataset storing origin anchor frame once per episode for dual-frame mode."""

    def __init__(
        self,
        currs: list,
        inits: list,
        init_idxs: list,
        prps: list,
        acts: list,
        rels: list,
        dual_frame: bool,
    ) -> None:
        self.currs = currs
        self.inits = inits
        self.init_idxs = init_idxs
        self.prps = prps
        self.acts = acts
        self.rels = rels
        self.dual_frame = dual_frame

    def __len__(self) -> int:
        return len(self.currs)

    def __getitem__(self, idx: int):
        img = self.currs[idx]
        if self.dual_frame:
            img = np.concatenate([self.inits[self.init_idxs[idx]], img], axis=0)
        return (
            torch.from_numpy(img.astype(np.float32)),
            torch.from_numpy(self.prps[idx]),
            torch.from_numpy(self.acts[idx]),
            torch.from_numpy(self.rels[idx]),
        )


def _render_views(
    cams: list[VisualCameraRenderer], data: mujoco.MjData, add_noise: bool, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    if len(cams) == 1:
        return cams[0].render_rgbd(data, add_noise=add_noise, rng=rng)
    rgbd_list, raw_list = [], []
    for c in cams:
        rgbd_i, raw_i = c.render_rgbd(data, add_noise=add_noise, rng=rng)
        rgbd_list.append(rgbd_i)
        raw_list.append(raw_i)
    return np.concatenate(rgbd_list, axis=0), np.hstack(raw_list)


HARD_MINING_CORE_WEAK = ("soft2", "set50", "force")
HARD_MINING_MID_WEAK = ("soft1", "soft5", "soft4", "measure", "trig_menu")
HARD_MINING_EASY = ("acquire", "save_recall", "display", "utility", "default", "help")


def _collect_dagger_episodes(
    env: OscilloscopeEnv,
    cams: list[VisualCameraRenderer],
    teacher_ppo,
    student: VisualVisuomotorNet,
    device: torch.device,
    episodes_per_btn: int,
    beta_teacher: float,
    seed_base: int,
    proprio_dim: int = 32,
    dual_frame: bool = False,
    init_offset: int = 0,
    target_buttons: tuple[str, ...] | None = None,
    use_goal_mask: bool = False,
    mask_sigma_px: float = 3.5,
    mask_jitter_px: float = 1.8,
    img_size: int = IMG_SIZE,
    hard_mining: bool = False,
    teacher_yz_m: float = 0.0025,
    teacher_closed_yaw: bool = False,
    teacher_dx_m: float = 0.010,
) -> tuple[list[np.ndarray], list[np.ndarray], list[int], list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Collect RGB-D (or 5-ch RGB-D+GoalMask) float16 frames + proprio + teacher actions + relative XYZ."""
    imgs, inits, init_idxs, proprios, acts, rels = [], [], [], [], [], []
    rng = np.random.default_rng(seed_base)
    student.eval()
    pure_teacher = beta_teacher >= 0.999
    buttons = target_buttons if target_buttons is not None else BUTTON_TARGETS
    for btn_i, btn in enumerate(buttons):
        env.target_spec = btn
        if hard_mining and env.layout == "all24":
            if btn in HARD_MINING_CORE_WEAK:
                ep_quota = max(1, int(round(episodes_per_btn * 2.5)))
            elif btn in HARD_MINING_MID_WEAK:
                ep_quota = max(1, int(round(episodes_per_btn * 1.75)))
            elif btn in HARD_MINING_EASY:
                ep_quota = max(1, int(round(episodes_per_btn * 0.5)))
            else:
                ep_quota = episodes_per_btn
        else:
            ep_quota = int(round(episodes_per_btn * 1.5)) if (env.layout == "all24" and btn in HARD_GAP_BUTTONS) else episodes_per_btn
        max_attempts = ep_quota * 3 if pure_teacher else ep_quota
        collected, attempt = 0, 0
        while collected < ep_quota and attempt < max_attempts:
            obs, _ = env.reset(seed=seed_base + attempt * 7 + btn_i * 13)
            attempt += 1
            for c in cams:
                c.randomize_episode(rng)
            mujoco.mj_forward(env.model, env.data)
            goal_mask = (
                _project_goal_mask(
                    env.model, env.data, cams[0].cam_id, env.data.site_xpos[env._target_sid()].copy(),
                    img_size=img_size, sigma_px=mask_sigma_px, jitter_px=mask_jitter_px, rng=rng,
                )
                if use_goal_mask
                else None
            )
            expert_state = {"phase": 0}
            ep_imgs, ep_prps, ep_acts, ep_rels = [], [], [], []
            rgbd_init: np.ndarray | None = None
            done, last_info = False, {}
            while not done:
                rgbd, _ = _render_views(cams, env.data, add_noise=True, rng=rng)
                if goal_mask is not None:
                    rgbd = np.concatenate([rgbd, goal_mask], axis=0)
                if rgbd_init is None:
                    rgbd_init = rgbd.astype(np.float16)
                prop = extract_proprio_and_goal(obs, btn, proprio_dim=proprio_dim, use_goal_mask=use_goal_mask)
                rel = ((env.data.site_xpos[env._target_sid()] - env.data.site_xpos[env._sid_idx]) / 0.05).astype(np.float32)
                a_star = _teacher_action(
                    teacher_ppo, obs, env=env, expert_state=expert_state,
                    teacher_yz_m=teacher_yz_m, closed_yaw=teacher_closed_yaw,
                    teacher_dx_m=teacher_dx_m,
                )
                ep_imgs.append(rgbd.astype(np.float16))
                ep_prps.append(prop)
                ep_acts.append(a_star)
                ep_rels.append(rel)
                if rng.random() < beta_teacher:
                    a_exec = a_star
                else:
                    inp_img = np.concatenate([rgbd_init.astype(np.float32), rgbd], axis=0) if dual_frame else rgbd
                    with torch.no_grad():
                        a_exec = student(
                            torch.from_numpy(inp_img[None]).to(device),
                            torch.from_numpy(prop[None]).to(device),
                        ).cpu().numpy()[0]
                obs, _, term, trunc, last_info = env.step(a_exec)
                done = term or trunc
            if pure_teacher and not last_info.get("is_safe_success", False):
                continue
            if (not pure_teacher) and (last_info.get("over_force", False) or last_info.get("wrong_btn", False)) and len(ep_imgs) > 3:
                ep_imgs, ep_prps, ep_acts, ep_rels = ep_imgs[:-3], ep_prps[:-3], ep_acts[:-3], ep_rels[:-3]
            if rgbd_init is None or not ep_imgs:
                continue
            ep_init_id = init_offset + len(inits)
            inits.append(rgbd_init)
            init_idxs.extend([ep_init_id] * len(ep_imgs))
            imgs.extend(ep_imgs)
            proprios.extend(ep_prps)
            acts.extend(ep_acts)
            rels.extend(ep_rels)
            collected += 1
    return imgs, inits, init_idxs, proprios, acts, rels


def _evaluate_visual_student(
    student: VisualVisuomotorNet,
    device: torch.device,
    cam_names: list[str],
    episodes_per_tgt: int = 20,
    eval_seed: int = 2026,
    save_strip: bool = True,
    proprio_dim: int = 32,
    dual_frame: bool = False,
    strip_name: str = "",
    layout: str = "3btn",
    target_buttons: tuple[str, ...] | None = None,
    use_goal_mask: bool = False,
    mask_sigma_px: float = 3.5,
    mask_jitter_px: float = 1.8,
    robust_dr: bool = False,
    robust_pos_m: float = 0.03,
    robust_rot_deg: float = 5.0,
    robust_fovy_deg: float = 1.5,
    strip_dir: Path | None = None,
    img_size: int = IMG_SIZE,
) -> dict:
    """Closed-loop evaluation using ONLY RGB-D (or 5-ch RGB-D+GoalMask) + joint encoders."""
    student.eval()
    env = OscilloscopeEnv(task="press", target="ch1", domain_rand=True, layout=layout)
    cams = [
        VisualCameraRenderer(
            env.model,
            cam_name=cn,
            domain_rand=True,
            robust_dr=robust_dr,
            robust_pos_m=robust_pos_m,
            robust_rot_deg=robust_rot_deg,
            robust_fovy_deg=robust_fovy_deg,
            img_size=img_size,
        )
        for cn in cam_names
    ]
    rng = np.random.default_rng(eval_seed)
    buttons = target_buttons if target_buttons is not None else BUTTON_TARGETS
    breakdown = {}
    all_s, all_safe, all_over, all_wrong, all_r, all_f = [], [], [], [], [], []
    strip_frames = []

    for b_idx, btn in enumerate(buttons):
        env.target_spec = btn
        succs, safes, overs, wrongs, rews, forces, obs_fs, depths = [], [], [], [], [], [], [], []
        for ep in range(episodes_per_tgt):
            obs, _ = env.reset(seed=eval_seed + 974 + ep + b_idx * 17)
            for c in cams:
                c.randomize_episode(rng)
            mujoco.mj_forward(env.model, env.data)
            goal_mask = (
                _project_goal_mask(
                    env.model, env.data, cams[0].cam_id, env.data.site_xpos[env._target_sid()].copy(),
                    img_size=img_size, sigma_px=mask_sigma_px, jitter_px=mask_jitter_px, rng=rng,
                )
                if use_goal_mask
                else None
            )
            rgbd_init: np.ndarray | None = None
            done, ep_r, step_i, last_info = False, 0.0, 0, {}
            while not done:
                rgbd, raw_rgb = _render_views(cams, env.data, add_noise=True, rng=rng)
                if goal_mask is not None:
                    rgbd = np.concatenate([rgbd, goal_mask], axis=0)
                if rgbd_init is None:
                    rgbd_init = rgbd
                if save_strip and ep == 0 and step_i in (0, 12, 24) and len(strip_frames) < 16:
                    fr = raw_rgb.copy()
                    if goal_mask is not None:
                        gm = goal_mask[0]
                        fr[:, :, 0] = np.clip(fr[:, :, 0].astype(np.float32) + gm * 180.0, 0, 255).astype(np.uint8)
                    strip_frames.append(fr)
                prop = extract_proprio_and_goal(obs, btn, proprio_dim=proprio_dim, use_goal_mask=use_goal_mask)
                inp_img = np.concatenate([rgbd_init, rgbd], axis=0) if dual_frame else rgbd
                with torch.no_grad():
                    act = student(
                        torch.from_numpy(inp_img[None]).to(device),
                        torch.from_numpy(prop[None]).to(device),
                    ).cpu().numpy()[0]
                obs, r, term, trunc, last_info = env.step(act)
                ep_r += r
                step_i += 1
                done = term or trunc
                if save_strip and ep == 0 and done and len(strip_frames) < 16:
                    _, end_rgb = _render_views(cams, env.data, add_noise=False, rng=rng)
                    strip_frames.append(end_rgb)
            succs.append(1.0 if last_info.get("is_success") else 0.0)
            safes.append(1.0 if last_info.get("is_safe_success") else 0.0)
            overs.append(1.0 if last_info.get("over_force") else 0.0)
            wrongs.append(1.0 if last_info.get("wrong_btn") else 0.0)
            rews.append(ep_r)
            forces.append(float(last_info.get("max_force_N", 0.0)))
            obs_fs.append(float(last_info.get("max_obs_force_N", 0.0)))
            depths.append(float(last_info.get("depth_mm", 0.0)))
        breakdown[btn] = {
            "success_rate": round(float(np.mean(succs)), 3),
            "safe_success_rate": round(float(np.mean(safes)), 3),
            "over_force_rate": round(float(np.mean(overs)), 3),
            "wrong_btn_rate": round(float(np.mean(wrongs)), 3),
            "mean_reward": round(float(np.mean(rews)), 2),
            "mean_max_force_N": round(float(np.mean(forces)), 2),
            "mean_obs_force_N": round(float(np.mean(obs_fs)), 2),
            "mean_depth_mm": round(float(np.mean(depths)), 2),
        }
        all_s.extend(succs); all_safe.extend(safes); all_over.extend(overs)
        all_wrong.extend(wrongs); all_r.extend(rews); all_f.extend(forces)

    if save_strip and strip_frames:
        fw, fh = strip_frames[0].shape[1], strip_frames[0].shape[0]
        cols = min(4, len(strip_frames))
        rows = (len(strip_frames) + cols - 1) // cols
        canvas = Image.new("RGB", (cols * fw, rows * fh))
        for idx, fr in enumerate(strip_frames[: rows * cols]):
            canvas.paste(Image.fromarray(fr), ((idx % cols) * fw, (idx // cols) * fh))
        out_dir = strip_dir if strip_dir is not None else LAB_DIR
        out_dir.mkdir(parents=True, exist_ok=True)
        fname = f"visual_policy_rollout_{strip_name}.png" if strip_name else "visual_policy_rollout.png"
        canvas.save(out_dir / fname)

    for c in cams:
        c.close()
    env.close()
    return {
        "episodes_total": len(all_s),
        "overall_success_rate": round(float(np.mean(all_s)), 3),
        "overall_safe_success_rate": round(float(np.mean(all_safe)), 3),
        "overall_over_force_rate": round(float(np.mean(all_over)), 3),
        "overall_wrong_btn_rate": round(float(np.mean(all_wrong)), 3),
        "overall_mean_reward": round(float(np.mean(all_r)), 2),
        "overall_mean_max_force_N": round(float(np.mean(all_f)), 2),
        "per_target": breakdown,
    }


def _train_one_round(
    student: VisualVisuomotorNet,
    opt: torch.optim.Optimizer,
    loader: DataLoader,
    act_w: torch.Tensor,
    device: torch.device,
    lr_rnd: float,
    epochs: int,
    shift_pad: int,
    aux_weight: float,
    wrist_drop_idx: int,
) -> float:
    for pg in opt.param_groups:
        pg["lr"] = lr_rnd
        pg["initial_lr"] = lr_rnd
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=max(1e-5, lr_rnd * 0.15))
    student.train()
    last_loss = 0.0
    for _ in range(epochs):
        losses = []
        for b_img, b_prp, b_act, b_rel in loader:
            b_img = b_img.to(device, non_blocking=True)
            if shift_pad > 0 and student.n_views == 1:
                b_img = _random_shift_4px(b_img, pad=shift_pad)
            if wrist_drop_idx >= 0:
                mask = (torch.rand(b_img.size(0), device=device) < 0.15).view(-1, 1, 1, 1)
                c0 = wrist_drop_idx * 4
                b_img[:, c0 : c0 + 4] = b_img[:, c0 : c0 + 4].masked_fill(mask, 0.0)
            b_prp = b_prp.to(device, non_blocking=True)
            b_act = b_act.to(device, non_blocking=True)
            if aux_weight > 0.0 and student.aux is not None:
                pred, aux_pred = student(b_img, b_prp, return_aux=True)
                l_aux = aux_weight * F.smooth_l1_loss(aux_pred, b_rel.to(device, non_blocking=True), beta=0.1)
            else:
                pred, l_aux = student(b_img, b_prp), 0.0
            l1 = F.smooth_l1_loss(pred, b_act, beta=0.05, reduction="none")
            l2 = F.mse_loss(pred, b_act, reduction="none")
            loss = ((l1 + 0.5 * l2) * act_w).mean() + l_aux
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.item()))
        sched.step()
        last_loss = float(np.mean(losses))
    return last_loss


def _run_eval_only(args: argparse.Namespace, device: torch.device) -> None:
    ckpt_pt = Path(args.eval_only)
    blob = torch.load(ckpt_pt, map_location=device, weights_only=True)
    proprio_dim = int(blob.get("proprio_dim", 29))
    in_channels = int(blob.get("in_channels", 4))
    aux_head = bool(blob.get("aux_head", False))
    n_views = int(blob.get("n_views", 1))
    cam_names = list(blob.get("cameras") or [blob.get("camera", args.camera)])
    dual_frame = n_views == 1 and in_channels == 8
    student = VisualVisuomotorNet(
        proprio_dim=proprio_dim, in_channels=in_channels, aux_head=aux_head, n_views=n_views
    ).to(device)
    student.load_state_dict(blob["state_dict"])
    total_ep = args.eval_episodes * len(BUTTON_TARGETS)
    t0 = time.time()
    eval_res = _evaluate_visual_student(
        student, device, cam_names, episodes_per_tgt=args.eval_episodes,
        eval_seed=2026, save_strip=True, proprio_dim=proprio_dim, dual_frame=dual_frame,
        strip_name=f"{ckpt_pt.stem}_eval{total_ep}",
    )
    summary = {
        "checkpoint": str(ckpt_pt),
        "cameras": cam_names,
        "proprio_dim": proprio_dim,
        "in_channels": in_channels,
        "aux_head": aux_head,
        "eval_seed": 2026,
        "elapsed_s": round(time.time() - t0, 1),
        "eval": eval_res,
    }
    out_json = LOG_DIR / f"{ckpt_pt.stem}_eval{total_ep}.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== EVAL-ONLY SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="", help="Path to converged PPO teacher .zip (optional)")
    ap.add_argument("--camera", choices=["cam_bench_d435i", "cam_wrist_d435i"], default="")
    ap.add_argument("--cameras", default="", help="Comma-separated cameras for multi-view fusion")
    ap.add_argument("--dual-frame", action="store_true", help="Concatenate origin anchor RGB-D frame + current RGB-D frame (8-ch)")
    ap.add_argument("--shift-pad", type=int, default=None, help="Random shift pad px (default: 4 bench / 0 wrist or multi-view)")
    ap.add_argument("--aux-weight", type=float, default=0.0, help="Weight for training-only 3D relative XYZ aux head")
    ap.add_argument("--robust-dr", action="store_true", help="Enable wide bench camera DR + structured-light depth/lighting noise")
    ap.add_argument("--robust-pos-cm", type=float, default=5.0, help="Bench camera position DR half-range in cm when --robust-dr")
    ap.add_argument("--robust-rot-deg", type=float, default=8.0, help="Bench camera rotation DR half-range in deg when --robust-dr")
    ap.add_argument("--robust-fovy-deg", type=float, default=2.0, help="Bench camera fovy DR half-range in deg when --robust-dr")
    ap.add_argument("--layout", choices=["3btn", "all24"], default="3btn")
    ap.add_argument("--goal-mask", action="store_true", help="Use 5-ch RGB-D + static Frame-0 GoalMask (removes 3-D button one-hot)")
    ap.add_argument("--mask-sigma-px", type=float, default=3.5)
    ap.add_argument("--mask-jitter-px", type=float, default=1.8)
    ap.add_argument("--img-size", type=int, default=IMG_SIZE, help="Square camera input size (divisible by 8, default 128)")
    ap.add_argument("--resume", default="", help="Optional existing student .pt checkpoint to warm-start from")
    ap.add_argument("--hard-mining", action="store_true", help="Upweight weak seen buttons and downweight 100%-mastered seen buttons (layout=all24 only)")
    ap.add_argument("--teacher-yz-mm", type=float, default=2.5, help="Markovian corridor teacher YZ alignment threshold in mm (default 2.5)")
    ap.add_argument("--teacher-closed-yaw", action="store_true", help="Enable closed-loop bounded wrist yaw tracking in all24 Markovian teacher")
    ap.add_argument("--teacher-dx-mm", type=float, default=10.0, help="Markovian corridor teacher push-depth past target site in mm (default 10.0)")
    ap.add_argument("--rounds", type=int, default=4, help="DAgger online iteration rounds")
    ap.add_argument("--eps-per-btn", type=int, default=14, help="Episodes per button per DAgger round")
    ap.add_argument("--epochs-per-round", type=int, default=18)
    ap.add_argument("--eval-episodes", type=int, default=20, help="Test episodes per button (total = 3x)")
    ap.add_argument("--eval-only", default="", help="Evaluate an existing .pt checkpoint without training")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--save-name", default="visual_student_rgbd")
    return ap.parse_args()


def main() -> None:
    args = _parse_args()
    for d in (CKPT_DIR, LOG_DIR):
        d.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.eval_only:
        if not args.camera:
            args.camera = "cam_bench_d435i"
        _run_eval_only(args, device)
        return
    if args.cameras and (args.camera or args.dual_frame):
        raise SystemExit("Error: --cameras is mutually exclusive with --camera and --dual-frame")
    if args.cameras:
        cam_names = [c.strip() for c in args.cameras.split(",") if c.strip()]
        valid = {"cam_bench_d435i", "cam_wrist_d435i"}
        if len(cam_names) < 2 or any(c not in valid for c in cam_names):
            raise SystemExit(f"Error: invalid --cameras={args.cameras}")
    else:
        cam_names = [args.camera or "cam_bench_d435i"]
    n_views = len(cam_names)
    use_goal_mask = bool(args.goal_mask)
    shift_pad = args.shift_pad if args.shift_pad is not None else (4 if cam_names == ["cam_bench_d435i"] else 0)
    aux_head = args.aux_weight > 0.0
    base_ch = 5 if use_goal_mask else 4
    in_channels = base_ch * n_views * (2 if args.dual_frame else 1)
    wrist_drop_idx = cam_names.index("cam_wrist_d435i") if (n_views > 1 and "cam_wrist_d435i" in cam_names) else -1
    proprio_dim = 29 if use_goal_mask else 32
    ckpt_root = CKPT_DIR / "all24" if args.layout == "all24" else CKPT_DIR
    log_root = LOG_DIR / "all24" if args.layout == "all24" else LOG_DIR
    fig_root = (LAB_DIR / "figures" / "all24") if args.layout == "all24" else LAB_DIR
    for d in (ckpt_root, log_root, fig_root):
        d.mkdir(parents=True, exist_ok=True)
    train_buttons = (
        tuple(k for k in ALL24_BUTTON_TARGETS if k not in HELD_OUT_BUTTONS)
        if args.layout == "all24"
        else BUTTON_TARGETS
    )

    if args.img_size % 8 != 0:
        raise SystemExit(f"Error: --img-size must be divisible by 8, got {args.img_size}")
    img_size = int(args.img_size)
    teacher_ppo = PPO.load(args.teacher, device="cpu") if (args.teacher and Path(args.teacher).exists()) else None
    t_src = args.teacher if teacher_ppo is not None else "compliant_corridor_expert_markovian"
    robust_pos_m = args.robust_pos_cm * 0.01
    teacher_yz_m = float(args.teacher_yz_mm) * 0.001
    teacher_dx_m = float(args.teacher_dx_mm) * 0.001
    print(
        f"[VisualStudent] device={device} layout={args.layout} goal_mask={use_goal_mask} img={img_size} in_ch={in_channels} "
        f"proprio={proprio_dim} cameras={cam_names} shift_pad={shift_pad} aux_w={args.aux_weight} "
        f"hard_mining={args.hard_mining} teacher_yz_mm={args.teacher_yz_mm} teacher_dx_mm={args.teacher_dx_mm} closed_yaw={args.teacher_closed_yaw} resume={args.resume or 'none'} "
        f"robust_dr={args.robust_dr} (±{args.robust_pos_cm}cm/±{args.robust_rot_deg}deg/±{args.robust_fovy_deg}fovy) "
        f"teacher={t_src} n_train_btns={len(train_buttons)}",
        flush=True,
    )

    t0 = time.time()
    student = VisualVisuomotorNet(
        proprio_dim=proprio_dim, in_channels=in_channels, aux_head=aux_head, n_views=n_views, img_size=img_size
    ).to(device)
    if args.resume:
        resume_path = Path(args.resume)
        if not resume_path.exists():
            raise SystemExit(f"Error: --resume checkpoint not found: {resume_path}")
        r_blob = torch.load(resume_path, map_location=device, weights_only=True)
        student.load_state_dict(r_blob["state_dict"], strict=True)
        print(f"[Resume] loaded {resume_path} (img={r_blob.get('img_size')}, in_ch={r_blob.get('in_channels')}, proprio={r_blob.get('proprio_dim')})", flush=True)
    opt = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=1e-4)
    yaw_w = 1.5 if args.teacher_closed_yaw else 1.0
    act_w = torch.tensor([2.5, 2.5, 2.5, 1.0, 1.0, yaw_w, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5], device=device)
    env = OscilloscopeEnv(task="press", target="ch1", domain_rand=True, layout=args.layout, max_steps=180 if args.layout == "all24" else 160)
    cams = [
        VisualCameraRenderer(
            env.model,
            cam_name=cn,
            domain_rand=True,
            robust_dr=args.robust_dr,
            robust_pos_m=robust_pos_m,
            robust_rot_deg=args.robust_rot_deg,
            robust_fovy_deg=args.robust_fovy_deg,
            img_size=img_size,
        )
        for cn in cam_names
    ]

    buf_img, buf_init, buf_init_idx, buf_prp, buf_act, buf_rel = [], [], [], [], [], []
    if args.resume and args.layout == "all24":
        base_betas = [0.50, 0.25, 0.10, 0.0]
        betas = base_betas[: args.rounds] + [0.0] * max(0, args.rounds - len(base_betas))
    elif args.layout == "all24" and args.rounds >= 6:
        betas = [1.0, 0.75, 0.50, 0.25, 0.10] + [0.0] * (args.rounds - 5)
    else:
        betas = [1.0] + [max(0.0, 0.5 - 0.25 * i) for i in range(max(0, args.rounds - 1))]
    best_score, best_state, best_val, val_history = None, None, None, []
    if args.hard_mining and args.layout == "all24":
        val_buttons = ("soft2", "set50", "force", "soft5") + HELD_OUT_BUTTONS
    elif args.layout == "all24":
        val_buttons = ("ch1", "default", "set50", "force") + HELD_OUT_BUTTONS
    else:
        val_buttons = None
    val_start_rnd = 0 if (args.resume and args.layout == "all24") else max(0, len(betas) - (3 if args.layout == "all24" else 2))
    for rnd, beta in enumerate(betas):
        imgs, inits, init_idxs, prps, acts, rels = _collect_dagger_episodes(
            env, cams, teacher_ppo, student, device, args.eps_per_btn, beta,
            seed_base=500 + rnd * 200, proprio_dim=proprio_dim, dual_frame=args.dual_frame, init_offset=len(buf_init),
            target_buttons=train_buttons, use_goal_mask=use_goal_mask,
            mask_sigma_px=args.mask_sigma_px, mask_jitter_px=args.mask_jitter_px,
            img_size=img_size, hard_mining=args.hard_mining, teacher_yz_m=teacher_yz_m,
            teacher_closed_yaw=args.teacher_closed_yaw, teacher_dx_m=teacher_dx_m,
        )
        buf_img.extend(imgs); buf_init.extend(inits); buf_init_idx.extend(init_idxs)
        buf_prp.extend(prps); buf_act.extend(acts); buf_rel.extend(rels)
        ds = _VisualDataset(buf_img, buf_init, buf_init_idx, buf_prp, buf_act, buf_rel, dual_frame=args.dual_frame)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=False)
        lr_rnd = args.lr * (0.85 ** rnd)
        last_loss = _train_one_round(
            student, opt, loader, act_w, device, lr_rnd, args.epochs_per_round, shift_pad, args.aux_weight, wrist_drop_idx
        )
        msg = f"  [DAgger round {rnd+1}/{len(betas)}] beta={beta:.2f} lr={lr_rnd:.2e} dataset={len(ds)} samples loss={last_loss:.5f}"
        if rnd >= val_start_rnd:
            val = _evaluate_visual_student(
                student, device, cam_names, episodes_per_tgt=3 if args.layout == "all24" else 5, eval_seed=9000,
                save_strip=False, proprio_dim=proprio_dim, dual_frame=args.dual_frame,
                layout=args.layout, target_buttons=val_buttons, use_goal_mask=use_goal_mask,
                mask_sigma_px=args.mask_sigma_px, mask_jitter_px=args.mask_jitter_px,
                robust_dr=args.robust_dr, robust_pos_m=robust_pos_m,
                robust_rot_deg=args.robust_rot_deg, robust_fovy_deg=args.robust_fovy_deg,
                img_size=img_size,
            )
            score = (val["overall_safe_success_rate"], val["overall_success_rate"], -val["overall_mean_max_force_N"])
            rec = {"round": rnd + 1, "safe": val["overall_safe_success_rate"], "succ": val["overall_success_rate"], "force_N": val["overall_mean_max_force_N"]}
            val_history.append(rec)
            msg += f" | val_safe={rec['safe']:.3f} val_succ={rec['succ']:.3f} val_F={rec['force_N']:.2f}N"
            if best_score is None or score > best_score:
                best_score, best_val = score, rec
                best_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
                msg += " [BEST]"
        print(msg, flush=True)

    for c in cams:
        c.close()
    env.close()
    if best_state is not None:
        student.load_state_dict(best_state)
    ckpt_pt = ckpt_root / f"{args.save_name}.pt"
    blob = {
        "state_dict": student.state_dict(), "camera": cam_names[0], "cameras": cam_names,
        "n_views": n_views, "img_size": img_size, "proprio_dim": proprio_dim,
        "in_channels": in_channels, "aux_head": aux_head,
        "layout": args.layout, "goal_mask": use_goal_mask,
        "mask_sigma_px": args.mask_sigma_px, "mask_jitter_px": args.mask_jitter_px,
    }
    torch.save(blob, ckpt_pt)
    if args.layout == "all24":
        eval_res = _evaluate_visual_student(
            student, device, cam_names, episodes_per_tgt=5, eval_seed=2026,
            save_strip=True, proprio_dim=proprio_dim, dual_frame=args.dual_frame,
            strip_name=args.save_name, layout="all24", target_buttons=train_buttons,
            use_goal_mask=use_goal_mask, mask_sigma_px=args.mask_sigma_px, mask_jitter_px=args.mask_jitter_px,
            robust_dr=args.robust_dr, robust_pos_m=robust_pos_m,
            robust_rot_deg=args.robust_rot_deg, robust_fovy_deg=args.robust_fovy_deg,
            strip_dir=fig_root, img_size=img_size,
        )
        eval_heldout = _evaluate_visual_student(
            student, device, cam_names, episodes_per_tgt=10, eval_seed=2026,
            save_strip=True, proprio_dim=proprio_dim, dual_frame=args.dual_frame,
            strip_name=f"{args.save_name}_heldout4", layout="all24", target_buttons=HELD_OUT_BUTTONS,
            use_goal_mask=use_goal_mask, mask_sigma_px=args.mask_sigma_px, mask_jitter_px=args.mask_jitter_px,
            robust_dr=args.robust_dr, robust_pos_m=robust_pos_m,
            robust_rot_deg=args.robust_rot_deg, robust_fovy_deg=args.robust_fovy_deg,
            strip_dir=fig_root, img_size=img_size,
        )
    else:
        eval_res = _evaluate_visual_student(
            student, device, cam_names, episodes_per_tgt=args.eval_episodes, eval_seed=2026,
            save_strip=True, proprio_dim=proprio_dim, dual_frame=args.dual_frame, strip_name=args.save_name,
            img_size=img_size,
        )
        eval_heldout = None
    summary = {
        "save_name": args.save_name,
        "layout": args.layout,
        "goal_mask": use_goal_mask,
        "img_size": img_size,
        "mask_sigma_px": args.mask_sigma_px if use_goal_mask else None,
        "mask_jitter_px": args.mask_jitter_px if use_goal_mask else None,
        "modality": f"{'RGB-D+GoalMask' if use_goal_mask else 'RGB-D'} ({img_size}x{img_size}x{in_channels}) + {proprio_dim}D Proprio/FK",
        "camera": cam_names[0], "cameras": cam_names, "shift_pad": shift_pad,
        "aux_weight": args.aux_weight, "aux_head": aux_head, "robust_dr": args.robust_dr,
        "hard_mining": args.hard_mining, "teacher_yz_mm": args.teacher_yz_mm, "teacher_dx_mm": args.teacher_dx_mm, "teacher_closed_yaw": args.teacher_closed_yaw, "resume": args.resume or None,
        "robust_pos_cm": args.robust_pos_cm if args.robust_dr else 0.5,
        "robust_rot_deg": args.robust_rot_deg if args.robust_dr else 0.7,
        "robust_fovy_deg": args.robust_fovy_deg if args.robust_dr else 0.0,
        "device": str(device),
        "teacher": t_src, "dagger_rounds": len(betas), "total_samples": len(buf_img),
        "elapsed_s": round(time.time() - t0, 1), "checkpoint": str(ckpt_pt),
        "validation": {"best": best_val, "rounds": val_history},
        "eval": eval_res,
    }
    if eval_heldout is not None:
        summary["train_targets"] = list(train_buttons)
        summary["held_out_targets"] = list(HELD_OUT_BUTTONS)
        summary["eval_heldout"] = eval_heldout
    out_json = log_root / f"{args.save_name}_eval.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== VISUAL STUDENT EVALUATION SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
