"""The ball detector behind ball_tracker.pt (CKPT_ROOT), for inference only: `project_ball` takes the ego car's
and the ball's positions rather than a whole state vector in the corpus layout, so any model's
state layout can be projected. The training-label helpers are left out.

A per-frame ball detector for Rocket League video, and the camera model that labels it.

No dynamics, no rollout: one frame in, a heatmap of the ball's centre out (at 1/4 resolution)
and its peak, the score of which is the detector's "the ball is in view".

Labels come for free but not exactly. The recorded ball is projected through the ego's
ball-cam (`project_ball`: `figures.uncertainty_analysis.camera_pose`'s geometry, with the camera's
elevation following the ball's only partially - gain 0.58 and a 3.5 degree offset, fitted on 34
hand-marked frames; held-out median error 13 px, 90th percentile 45 px). That is a prior with a
tolerance, not a pixel label, so the detector trains on it weakly (`weak_loss`): the heatmap
must peak somewhere inside a window around the projection (a window of 28 + 1.2 r px) and be
quiet everywhere else; where the projection says the ball is not in view the whole frame is
negative. Which pixel inside the window is the ball, the net has to learn from what a ball looks
like, since that is the one thing every window has in common.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

W, H = 512, 288
STRIDE = 4
CAM_GAIN, CAM_PITCH_DEG = 0.58, -3.52
BALL_RADIUS = 93.0


def project_ball(
    car: np.ndarray,
    ball: np.ndarray,
    gain=CAM_GAIN,
    pitch=CAM_PITCH_DEG,
    dist=270.0,
    height=110.0,
    fov=90.0,
) -> tuple[np.ndarray, ...]:
    """car, ball (T, 3) positions of one clip's ego car and ball -> (x, y, radius, depth) per
    frame, in pixels of the 512x288 frame (depth in uu, negative = behind the camera)."""
    car, ball = car.astype(np.float64), ball.astype(np.float64)
    to = ball - car
    hz = to.copy()
    hz[:, 2] = 0
    n = np.linalg.norm(hz, axis=-1, keepdims=True)
    hz = np.divide(hz, n, out=np.zeros_like(hz), where=n > 1e-6)
    pos = car - dist * hz
    pos[:, 2] += height
    v = ball - pos
    yaw = v.copy()
    yaw[:, 2] = 0
    yaw /= np.maximum(np.linalg.norm(yaw, axis=-1, keepdims=True), 1e-9)
    elev = np.arctan2(v[:, 2], np.linalg.norm(v[:, :2], axis=-1))
    th = gain * elev + np.radians(pitch)
    fwd = yaw * np.cos(th)[:, None]
    fwd[:, 2] = np.sin(th)
    upw = np.zeros_like(fwd)
    upw[:, 2] = 1
    r = np.cross(upw, fwd)
    r /= np.linalg.norm(r, axis=-1, keepdims=True)
    up = np.cross(fwd, r)
    depth = (v * fwd).sum(-1)
    f = (W / 2) / np.tan(np.radians(fov / 2))
    safe = np.where(np.abs(depth) < 1e-6, 1e-6, depth)
    x = W / 2 + f * (v * r).sum(-1) / safe
    y = H / 2 - f * (v * up).sum(-1) / safe
    return x, y, f * BALL_RADIUS / safe, depth


def block(cin, cout, stride=1, dilation=1):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride, padding=dilation, dilation=dilation, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class Res(nn.Module):
    def __init__(self, c, dilation=1):
        super().__init__()
        self.a, self.b = block(c, c, dilation=dilation), block(c, c, dilation=dilation)

    def forward(self, x):
        return x + self.b(self.a(x))


class BallNet(nn.Module):
    """Frame (b, 3, 288, 512) uint8 or float in [0, 255] -> heatmap logits (b, 72, 128)."""

    def __init__(self, width: int = 32):
        super().__init__()
        c = width
        self.stem = nn.Sequential(
            nn.Conv2d(3, c, 5, 2, 2, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True)
        )
        self.s1 = nn.Sequential(block(c, 2 * c, 2), Res(2 * c))  # /4
        self.s2 = nn.Sequential(block(2 * c, 4 * c, 2), Res(4 * c))  # /8
        self.s3 = nn.Sequential(block(4 * c, 6 * c, 2), Res(6 * c, 2), Res(6 * c, 4))  # /16
        self.u2 = block(6 * c + 4 * c, 4 * c)
        self.u1 = block(4 * c + 2 * c, 2 * c)
        self.head = nn.Conv2d(2 * c, 1, 1)

    def forward(self, x):
        x = x.float() / 255.0 - 0.5
        f1 = self.s1(self.stem(x))
        f2 = self.s2(f1)
        f3 = self.s3(f2)
        u2 = self.u2(torch.cat([F.interpolate(f3, size=f2.shape[-2:], mode="bilinear"), f2], 1))
        u1 = self.u1(torch.cat([F.interpolate(u2, size=f1.shape[-2:], mode="bilinear"), f1], 1))
        return self.head(u1)[:, 0]


@torch.no_grad()
def detect(model: BallNet, frames: torch.Tensor):
    """frames (n, 3, 288, 512) -> (x, y, score) per frame: the heatmap's peak in pixels of the
    frame (refined by the soft-argmax of the 5x5 around the peak) and its logit."""
    logits = model(frames)
    n, h, w = logits.shape
    score, idx = logits.flatten(1).max(1)
    py, px = idx // w, idx % w
    prob = torch.sigmoid(logits)
    out_x, out_y = [], []
    for i in range(n):
        y0, y1 = max(py[i] - 2, 0), min(py[i] + 3, h)
        x0, x1 = max(px[i] - 2, 0), min(px[i] + 3, w)
        p = prob[i, y0:y1, x0:x1]
        ys, xs = torch.meshgrid(
            torch.arange(y0, y1, device=p.device),
            torch.arange(x0, x1, device=p.device),
            indexing="ij",
        )
        out_x.append(((xs * p).sum() / p.sum() + 0.5) * STRIDE)
        out_y.append(((ys * p).sum() / p.sum() + 0.5) * STRIDE)
    return torch.stack(out_x), torch.stack(out_y), score


def load_model(path, device="cpu"):
    m = BallNet().to(device)
    ck = torch.load(path, map_location=device)
    m.load_state_dict(ck["state_dict"])
    return m.eval(), ck.get("step")
