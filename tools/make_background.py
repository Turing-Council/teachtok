#!/usr/bin/env python3
"""Render ORIGINAL "satisfying mobile gameplay" background loops for study videos.

A tiny numpy + Pillow software renderer (own perspective projection, painter's
algorithm, distance fog) draws one of two invented looks and pipes raw RGB frames
into ffmpeg. All motion is periodic, so the clip loops seamlessly. No game assets.

  runner  - chase cam behind a glowing cube hopping across a 3-lane voxel track
  parkour - first-person hops across floating candy-coloured voxel islands

Usage:
  uv run --with numpy --with pillow python tools/make_background.py --variant runner -o assets/backgrounds/runner.mp4
  uv run --with numpy --with pillow python tools/make_background.py --variant parkour -o assets/backgrounds/parkour.mp4

Output: 720x1280, 30 fps, 40 s, H.264 yuv420p, CRF 26 (capped at ~1.5 Mbit/s so
files stay <= 8 MB), +faststart, no audio.
"""
import argparse
import math
import os
import shutil
import subprocess
import sys
import time
from multiprocessing import Pool

import numpy as np
from PIL import Image, ImageDraw

W, H, SS = 720, 1280, 2  # output size; SS = supersampling factor (anti-aliasing)
FPS, SECONDS = 30, 40
NF = FPS * SECONDS
NEAR = 0.12
LIGHT = np.array([0.45, 0.8, -0.4]) / np.linalg.norm([0.45, 0.8, -0.4])
FACE_IDX = {"F": [0, 2, 3, 1], "K": [5, 7, 6, 4], "T": [2, 6, 7, 3],
            "D": [0, 1, 5, 4], "R": [1, 3, 7, 5], "L": [4, 6, 2, 0]}
PALETTE = [(255, 86, 140), (255, 160, 50), (255, 214, 64), (110, 220, 90), (60, 200, 235),
           (105, 125, 255), (185, 95, 255), (255, 110, 200), (40, 220, 180)]
TAU = 2 * math.pi


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def mix(a, b, k):
    return tuple(int(a[i] * (1 - k) + b[i] * k) for i in range(3))


class Faces:
    """Collects quads: verts (4x3), base colour, sort key point, layer, flags."""

    def __init__(self):
        self.rows = []

    def quad(self, pts, col, key, layer=4, two=False, ol=True, emit=False):
        self.rows.append((pts, col, key, layer, two, ol, emit))

    def box(self, lo, hi, col, faces="FTLRD", top=None, **kw):
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        c = np.array([[(lo, hi)[i & 1][0], (lo, hi)[(i >> 1) & 1][1], (lo, hi)[(i >> 2) & 1][2]]
                      for i in range(8)])
        self.corners(c, col, faces, top=top, **kw)

    def corners(self, c, col, faces="FTLRD", top=None, key=None, **kw):
        key = c.mean(0) if key is None else key
        for f in faces:
            self.quad(c[FACE_IDX[f]], top if (f == "T" and top is not None) else col, key, **kw)

    def arrays(self):
        if not self.rows:
            return {"v": np.zeros((0, 4, 3)), "col": np.zeros((0, 3)), "key": np.zeros((0, 3)),
                    "layer": np.zeros(0, int), "two": np.zeros(0, bool), "ol": np.zeros(0, bool),
                    "emit": np.zeros(0, bool), "n": np.zeros((0, 3))}
        r = list(zip(*self.rows))
        v = np.array(r[0], float)
        n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        return {"v": v, "col": np.array(r[1], float), "key": np.array(r[2], float),
                "layer": np.array(r[3], int), "two": np.array(r[4], bool), "ol": np.array(r[5], bool),
                "emit": np.array(r[6], bool), "n": n}


def tile_static(fa, D):
    """Three copies of one world period (z-D, z, z+D), sorted by key z for fast slicing."""
    out = {}
    for k, a in fa.items():
        if k in ("v", "key"):
            cs = []
            for m in (-1, 0, 1):
                b = a.copy()
                b[..., 2] += m * D
                cs.append(b)
            out[k] = np.concatenate(cs)
        else:
            out[k] = np.concatenate([a, a, a])
    order = np.argsort(out["key"][:, 2], kind="stable")
    out = {k: a[order] for k, a in out.items()}
    out["kz"] = out["key"][:, 2].copy()
    return out


def cam_matrix(yaw, pitch, roll):
    """Rows = right, up, forward. pitch > 0 looks down."""
    f = np.array([math.sin(yaw) * math.cos(pitch), -math.sin(pitch), math.cos(yaw) * math.cos(pitch)])
    r = np.array([math.cos(yaw), 0.0, -math.sin(yaw)])
    u = np.cross(f, r)
    cr, sr = math.cos(roll), math.sin(roll)
    return np.array([cr * r + sr * u, -sr * r + cr * u, f])


def gem(fb, c, spin, col=(90, 240, 255)):
    h, w = 0.34, 0.24
    ca, sa = math.cos(spin), math.sin(spin)
    c = np.asarray(c, float)
    pts = np.array([c + (0, h, 0), c + (w * ca, 0, w * sa), c - (0, h, 0), c - (w * ca, 0, w * sa)])
    k = 0.65 + 0.35 * abs(ca)
    fb.quad(pts, tuple(v * k for v in col), c, layer=4, two=True, ol=True, emit=True)


_GLOW = {}


def glow_mask(r):
    r = max(2, int(r))
    if r not in _GLOW:
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
        d = np.sqrt(xx * xx + yy * yy) / r
        _GLOW[r] = Image.fromarray((np.clip(1 - d, 0, 1) ** 2 * 255).astype(np.uint8), "L")
    return _GLOW[r]


# --------------------------------------------------------------------------- runner
class Runner:
    V, AV, VIEW, FOG0, FOG1, FOCAL = 15.0, 4.6, 85.0, 22.0, 85.0, 600.0
    FOGCOL = np.array([250, 150, 185.0])
    SKY = ((30, 30, 110), (120, 70, 200), (255, 150, 185), (70, 40, 110))  # top, mid, horizon, below
    LANES = np.array([-1.3, 0.0, 1.3])
    TR, JD, JH, U = 0.3, 0.62, 1.45, 10.0  # lane-change time, jump time/height, cart speed

    def __init__(self, seed=11):
        rng = np.random.default_rng(seed)
        V, AV = self.V, self.AV
        self.D = D = V * SECONDS

        # avatar lane schedule (returns to the centre lane before the loop point)
        ev_t, ev_l, t, lane = [], [], 0.6, 1
        while True:
            t += rng.uniform(1.1, 2.6)
            if t > SECONDS - 2.2:
                break
            lane = int(rng.choice([l for l in range(3) if abs(l - lane) == 1]))
            ev_t.append(t)
            ev_l.append(lane)
        if lane != 1:
            ev_t.append(SECONDS - 1.0)
            ev_l.append(1)
        self.ev_t, self.ev_l = np.array(ev_t), np.array([1] + ev_l)
        self.ev_dx = np.diff(self.LANES[self.ev_l])

        # oncoming carts: lane must be free of the avatar when they pass it
        self.carts, blocked = [], []
        t = 2.0
        while True:
            t += rng.uniform(3.0, 5.5)
            if t > SECONDS - 1.0:
                break
            free = [l for l in range(3) if l not in self.lanes_near(t, 0.45)]
            if not free:
                continue
            L = int(rng.choice(free))
            zp = V * t + AV
            hi = zp + self.U * (self.VIEW - AV) / (V + self.U) + 4
            self.carts.append((t, L, PALETTE[int(rng.integers(len(PALETTE)))]))
            blocked.append((L, zp - 8, hi))
        self.blocked = blocked

        # jumps over hurdles in the avatar's lane
        self.jumps, hurdles, t = [], [], 1.2
        while True:
            t += rng.uniform(0.5, 1.6)
            if t + self.JD > SECONDS - 0.3:
                break
            lanes = set()
            for s in np.linspace(t - 0.25, t + self.JD + 0.1, 8):
                lanes |= self.lanes_near(s, 0.0)
            zh = V * (t + self.JD / 2) + AV
            if len(lanes) == 1 and not self.is_blocked(lanes.pop(), zh):
                self.jumps.append(t)
                hurdles.append((self.lane_idx(t), zh))
                t += 1.2
        self.jumps = np.array(self.jumps)

        # gems along the avatar's path
        self.gems = []
        t = 0.8
        while t < SECONDS - 0.5:
            for k in range(6):
                tg = t + k * 0.11
                self.gems.append((V * tg + AV, float(self.lane_x(tg)), float(self.av_y(tg)) + 0.55))
            t += rng.uniform(1.6, 2.8)

        self.static = tile_static(self.build(rng, hurdles), D)

    # --- avatar motion (all periodic in SECONDS)
    def lane_x(self, t):
        t = np.asarray(t, float) % SECONDS
        return self.LANES[1] + (self.ev_dx * smooth((t[..., None] - self.ev_t) / self.TR)).sum(-1)

    def lane_idx(self, t):
        return int(self.ev_l[np.searchsorted(self.ev_t, t % SECONDS, "right")])

    def lanes_near(self, t, m):
        return {self.lane_idx(s) for s in np.linspace(t - m - self.TR, t + m, 7)}

    def av_y(self, t):
        t = np.asarray(t, float) % SECONDS
        u = (t[..., None] - self.jumps) / self.JD
        return (self.JH * 4 * u * (1 - u) * ((u > 0) & (u < 1))).sum(-1)

    def is_blocked(self, lane, z):
        return any(L == lane and (z - lo) % self.D < hi - lo for L, lo, hi in self.blocked)

    # --- world
    def build(self, rng, hurdles):
        fb, D = Faces(), self.D
        g1, g2 = (64, 52, 130), (54, 44, 112)
        for i, z in enumerate(np.arange(0, D, 4.0)):
            for s in (-1, 1):
                fb.quad(np.array([[s * 1.9, -0.6, z], [s * 1.9, -0.6, z + 4], [s * 40, -0.6, z + 4], [s * 40, -0.6, z]]),
                        (g1, g2)[i % 2], (s * 3, -0.6, z + 2), layer=0, two=True, ol=False)
        for z in np.arange(0, D, 8.0):
            fb.quad(np.array([[-1.95, -0.02, z], [-1.95, -0.02, z + 8], [1.95, -0.02, z + 8], [1.95, -0.02, z]]),
                    (30, 24, 66), (0, 0, z + 4), layer=1, two=True, ol=False)
        tA, tB = (150, 120, 255), (118, 92, 225)
        for i, z in enumerate(np.arange(0, D, 2.0)):
            for li, lx in enumerate(self.LANES):
                fb.quad(np.array([[lx - 0.6, 0, z], [lx - 0.6, 0, z + 1.9], [lx + 0.6, 0, z + 1.9], [lx + 0.6, 0, z]]),
                        (tA, tB)[(i + li) % 2], (lx, 0, z + 1), layer=2, two=True, ol=False)
        for i, z in enumerate(np.arange(0, D, 1.5)):
            c = ((245, 240, 255), (255, 70, 150))[i % 2]
            fb.box((-2.3, 0, z), (-1.95, 0.3, z + 1.5), c, faces="FTR", ol=False)
            fb.box((1.95, 0, z), (2.3, 0.3, z + 1.5), c, faces="FTL", ol=False)

        # side buildings with lit windows
        for s in (-1, 1):
            z = 0.0
            while z < D - 4:
                d = rng.uniform(3.0, 7.0)
                if z + d > D - 0.5:
                    d = D - 0.5 - z
                x0, wdt, h = 4.4 + rng.uniform(0, 1.2), rng.uniform(3, 6), rng.choice([rng.uniform(2, 5), rng.uniform(5, 13)])
                col = mix(PALETTE[int(rng.integers(len(PALETTE)))], (255, 255, 255), 0.15)
                lo, hi = (min(s * x0, s * (x0 + wdt)), -0.6, z), (max(s * x0, s * (x0 + wdt)), h, z + d)
                key = np.array([s * (x0 + wdt / 2), h / 2, z + d / 2])
                fb.box(lo, hi, col, faces="FT" + ("R" if s < 0 else "L"), key=key)
                wcol = mix(col, (255, 250, 210), 0.7)
                for wz in np.arange(z + 0.5, z + d - 0.9, 1.4):
                    for wy in np.arange(0.9, h - 0.8, 1.6):
                        xf = s * x0 - s * 0.02
                        fb.quad(np.array([[xf, wy, wz + 0.8], [xf, wy + 0.9, wz + 0.8], [xf, wy + 0.9, wz], [xf, wy, wz]])
                                if s > 0 else np.array([[xf, wy, wz], [xf, wy + 0.9, wz], [xf, wy + 0.9, wz + 0.8], [xf, wy, wz + 0.8]]),
                                wcol, key - (s * 0.05, 0, 0), ol=False, emit=True)
                z += d + rng.uniform(0.3, 2.0)

        # neon gates over the track
        for z in np.arange(30, D - 10, 48.0):
            c = PALETTE[int(rng.integers(len(PALETTE)))]
            for s in (-1, 1):
                fb.box((s * 2.4 - 0.25, 0, z), (s * 2.4 + 0.25, 5.2, z + 0.6), c)
            fb.box((-2.8, 4.6, z), (2.8, 5.3, z + 0.6), mix(c, (255, 255, 255), 0.3), emit=False)

        # hurdles (striped) in the avatar's lane
        for li, zh in hurdles:
            lx = self.LANES[li]
            for k in range(3):
                c = ((255, 255, 255), (255, 60, 90))[k % 2]
                fb.box((lx - 0.6 + k * 0.4, 0.25, zh - 0.15), (lx - 0.2 + k * 0.4, 0.75, zh + 0.15), c, faces="FTLR")
            for s in (-1, 1):
                fb.box((lx + s * 0.55 - 0.06, 0, zh - 0.1), (lx + s * 0.55 + 0.06, 0.25, zh + 0.1), (90, 90, 110), faces="FLR")

        # static blocks in lanes the avatar is not using
        z = 25.0
        while z < D - 6:
            ta = (z - self.AV) / self.V
            free = [l for l in range(3) if l not in self.lanes_near(ta, 0.45) and not self.is_blocked(l, z)
                    and not self.is_blocked(l, z + 2)]
            if free:
                L = int(rng.choice(free))
                lx = self.LANES[L]
                c = PALETTE[int(rng.integers(len(PALETTE)))]
                if rng.random() < 0.5:
                    for k in range(int(rng.integers(1, 3))):
                        fb.box((lx - 0.52, k * 1.04, z), (lx + 0.52, k * 1.04 + 1.04, z + 1.04), c,
                               top=mix(c, (255, 255, 255), 0.25))
                else:
                    fb.box((lx - 0.6, 0, z), (lx + 0.6, 1.1, z + 0.5), c, top=mix(c, (255, 255, 255), 0.3))
            z += rng.uniform(5.0, 9.0)
        return fb.arrays()

    def camera(self, t):
        ax = self.lane_x(t - 0.12)
        vel = float(self.lane_x(t + 0.05) - self.lane_x(t - 0.05)) / 0.1
        pos = np.array([0.6 * float(ax), 3.0 + 0.25 * float(self.av_y(t - 0.08)), self.V * t])
        return pos, cam_matrix(0.01 * vel, 0.25, -0.008 * vel)

    def dynamic(self, t, cam, fb, glows):
        V, AV, D = self.V, self.AV, self.D
        camz = cam[2]
        # avatar: glowing cube with squash/stretch and lean
        ax, ay = float(self.lane_x(t)), float(self.av_y(t))
        vel = float(self.lane_x(t + 0.03) - self.lane_x(t - 0.03)) / 0.06
        u = (t % SECONDS - self.jumps) / self.JD
        ju = float(np.sin(np.pi * np.clip(u, 0, 1)).max(initial=0))
        sx, sy = 0.42 * (1 - 0.1 * ju), 0.85 * (1 + 0.18 * ju)
        c = np.array([[(-sx, sx)[i & 1], (0, sy)[(i >> 1) & 1], (-0.38, 0.38)[(i >> 2) & 1]] for i in range(8)])
        a = -0.04 * vel
        rot = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
        base = np.array([ax, ay + 0.02, camz + AV])
        c = c @ rot.T + base
        fb.corners(c, (255, 170, 30), "FTLR", top=(255, 240, 140), key=base + (0, 0.4, 0), emit=True)
        p = np.array([[-0.22, 0.25, -0.385], [-0.22, 0.62, -0.385], [0.22, 0.62, -0.385], [0.22, 0.25, -0.385]])
        p[:, 1] *= sy / 0.85
        fb.quad(p @ rot.T + base, (255, 255, 235), base + (0, 0.4, -0.5), emit=True, ol=False)
        sh = 0.45 / (1 + 0.6 * ay)
        fb.quad(np.array([[ax - sh, 0.01, base[2] - sh], [ax - sh, 0.01, base[2] + sh], [ax + sh, 0.01, base[2] + sh],
                          [ax + sh, 0.01, base[2] - sh]]), (25, 18, 60), base, layer=3, two=True, ol=False)
        glows.append((base + (0, 0.45, 0), 1.3, (255, 210, 90), 0.35))
        # gems (vanish when collected, with a sparkle)
        for gz, gx, gy in self.gems:
            dz = (gz - camz + D / 2) % D - D / 2
            if AV < dz < self.VIEW:
                gem(fb, (gx, gy, camz + dz), 3.0 * t + gz * 0.3)
            elif AV - 2.5 < dz <= AV:
                k = (AV - dz) / 2.5
                glows.append(((gx, gy, camz + dz), 0.5 + 1.2 * k, (160, 255, 255), 0.8 * (1 - k)))
        # oncoming carts
        for tp, L, col in self.carts:
            dt = (tp - t + SECONDS / 2) % SECONDS - SECONDS / 2
            rel = AV + (V + self.U) * dt
            if -6 < rel < self.VIEW + 5:
                lx, z = self.LANES[L], camz + rel
                fb.box((lx - 0.56, 0.05, z), (lx + 0.56, 1.45, z + 3.2), col, top=mix(col, (255, 255, 255), 0.3))
                key = np.array([lx, 0.75, z - 0.05])
                fb.quad(np.array([[lx - 0.45, 0.75, z - 0.01], [lx - 0.45, 1.15, z - 0.01], [lx + 0.45, 1.15, z - 0.01],
                                  [lx + 0.45, 0.75, z - 0.01]]), (40, 40, 70), key, ol=False)
                for s in (-1, 1):
                    fb.quad(np.array([[lx + s * 0.38 - 0.1, 0.25, z - 0.01], [lx + s * 0.38 - 0.1, 0.45, z - 0.01],
                                      [lx + s * 0.38 + 0.1, 0.45, z - 0.01], [lx + s * 0.38 + 0.1, 0.25, z - 0.01]]),
                            (255, 250, 200), key, emit=True, ol=False)
        # sun on the horizon (drawn before geometry)
        glows.append(((0, 30, camz + 900), 260, (255, 215, 150), 0.9, True))


# --------------------------------------------------------------------------- parkour
class Parkour:
    P, VIEW, FOG0, FOG1, FOCAL = 48, 70.0, 14.0, 70.0, 520.0
    FOGCOL = np.array([255, 196, 220.0])
    SKY = ((60, 100, 230), (140, 150, 250), (255, 196, 220), (110, 80, 180))
    E, UA, UB, DIP = 2.2, 0.25, 0.8, 0.16

    def __init__(self, seed=5):
        rng = np.random.default_rng(seed)
        P = self.P
        self.T = SECONDS / P
        sp = rng.uniform(4.4, 6.2, P)
        self.pz = np.concatenate([[0.0], np.cumsum(sp)[:-1]])
        self.D = D = float(sp.sum())
        i = np.arange(P)
        ph = rng.uniform(0, TAU, 3)
        self.px = 2.8 * np.sin(TAU * 2 * i / P + ph[0]) + 1.3 * np.sin(TAU * 5 * i / P + ph[1]) + rng.uniform(-0.6, 0.6, P)
        self.py = 0.8 * np.sin(TAU * 3 * i / P + ph[2]) + rng.uniform(-0.3, 0.3, P)
        self.gems = [k for k in range(P) if k % 3 == 1]
        self.static = tile_static(self.build(rng), D)

    def center(self, k):
        q, r = divmod(int(k), self.P)
        return np.array([self.px[r], self.py[r], self.pz[r] + q * self.D])

    def path_xz(self, s):
        i = math.floor(s)
        u = s - i
        p0, p1, p2, p3 = (self.center(i + d) for d in (-1, 0, 1, 2))
        return 0.5 * (2 * p1 + (-p0 + p2) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u * u + (-p0 + 3 * p1 - 3 * p2 + p3) * u ** 3)

    def eye_y(self, s):
        i = math.floor(s)
        u = s - i
        yi, yn = self.py[i % self.P], self.py[(i + 1) % self.P]
        g_len = 1 - self.UB + self.UA
        if u < self.UA:
            return yi + self.E - self.DIP * math.sin(math.pi * (u + 1 - self.UB) / g_len)
        if u > self.UB:
            return yn + self.E - self.DIP * math.sin(math.pi * (u - self.UB) / g_len)
        w = (u - self.UA) / (self.UB - self.UA)
        return yi + (yn - yi) * w + self.E + (0.8 + 0.6 * max(0.0, yn - yi)) * 4 * w * (1 - w)

    def yaw(self, s):
        d = self.path_xz(s + 0.8) - self.path_xz(s)
        return math.atan2(d[0], d[2])

    def camera(self, t):
        s = t / self.T
        p = self.path_xz(s)
        vy = (self.eye_y(s + 0.12) - self.eye_y(s - 0.12)) / (0.24 * self.T)
        pitch = float(np.clip(0.3 - 0.03 * vy, 0.12, 0.5))
        roll = -0.5 * (self.yaw(s + 0.2) - self.yaw(s - 0.2))
        return np.array([p[0], self.eye_y(s), p[2]]), cam_matrix(self.yaw(s), pitch, roll)

    def voxels(self, fb, cells, origin, size, col_fn):
        for (a, b, c) in cells:
            lo = np.array(origin) + np.array([a, b, c]) * size
            faces = "".join(f for f, d in (("F", (0, 0, -1)), ("T", (0, 1, 0)), ("L", (-1, 0, 0)),
                                            ("R", (1, 0, 0)), ("D", (0, -1, 0)))
                            if (a + d[0], b + d[1], c + d[2]) not in cells)
            side, top = col_fn(a, b, c)
            fb.box(lo, lo + size, side, faces=faces, top=top)

    def build(self, rng):
        fb, D, P = Faces(), self.D, self.P
        for k in range(P):
            n = int(rng.choice([2, 3, 3, 3]))
            base = PALETTE[int(rng.integers(len(PALETTE)))]
            cells = {(a, 0, c) for a in range(n) for c in range(n)}
            for a in range(n):
                for c in range(n):  # hang deeper under the middle: floating-island silhouette
                    edge = (a in (0, n - 1)) + (c in (0, n - 1))
                    for dd in range(1, max(0, int(rng.integers(1, 4)) - edge * (n - 2) - (n == 2)) + 1):
                        cells.add((a, -dd, c))
            org = (self.px[k] - n / 2, self.py[k] - 1, self.pz[k] - n / 2)

            def colf(a, b, c, base=base):
                v = 0.06 * (((a + c) % 2) * 2 - 1)
                top = mix(base, (255, 255, 255) if v > 0 else (0, 0, 0), abs(v) + 0.05)
                side = mix(base, (70, 45, 110), 0.25 + 0.2 * min(-b, 2)) if b < 0 else mix(base, (255, 255, 255), 0.1)
                return side, top
            self.voxels(fb, cells, org, 1.0, colf)
        # stray floating cubes beside the route
        for z in np.arange(0, D, 2.6):
            x0 = float(np.interp(z, np.append(self.pz, D), np.append(self.px, self.px[0])))
            s = rng.uniform(0.6, 1.5)
            x = x0 + rng.choice([-1, 1]) * rng.uniform(4.0, 11.0)
            y = rng.uniform(-5, 6)
            c = PALETTE[int(rng.integers(len(PALETTE)))]
            fb.box((x, y, z), (x + s, y + s, z + s), mix(c, (255, 255, 255), 0.1), top=mix(c, (255, 255, 255), 0.35))
        # big distant islands
        for z in np.arange(10, D, 22.0):
            for side in (-1, 1):
                if rng.random() < 0.35:
                    continue
                x, y, sz = side * rng.uniform(17, 30), rng.uniform(-6, 5), 2.2
                c = PALETTE[int(rng.integers(len(PALETTE)))]
                cells = {(a, 0, b) for a in range(3) for b in range(3)} | {(1, -1, 1), (1, -2, 1), (0, -1, 1), (1, -1, 0)}
                if rng.random() < 0.5:
                    cells |= {(1, 1, 1), (1, 2, 1)}
                self.voxels(fb, cells, (x, y, z), sz,
                            lambda a, b, cc, c=c: (mix(c, (70, 45, 110), 0.35) if b < 0 else c, mix(c, (255, 255, 255), 0.3)))
        # cloud sea far below
        for z in np.arange(0, D, 9.0):
            x, w, d = rng.uniform(-35, 35), rng.uniform(5, 12), rng.uniform(4, 9)
            fb.box((x, -18, z), (x + w, -17 + rng.uniform(0, 0.8), z + d), (200, 170, 235), faces="FTLR",
                   layer=0, ol=False, emit=True)
        return fb.arrays()

    def dynamic(self, t, cam, fb, glows):
        D = self.D
        for k in self.gems:
            s0 = k + 0.5 * (self.UA + self.UB)
            g = np.array([*self.path_xz(s0)[:1], self.eye_y(s0) - 0.7, self.path_xz(s0)[2]])
            dz = (g[2] - cam[2] + D / 2) % D - D / 2
            pos = (g[0], g[1], cam[2] + dz)
            if 1.6 < dz < self.VIEW:
                gem(fb, pos, 3.0 * t + k, (255, 230, 80))
                glows.append((pos, 0.9, (255, 220, 90), 0.35))
            elif -1.0 < dz <= 1.6:
                q = (1.6 - dz) / 2.6
                glows.append((pos, 0.4 + 1.2 * q, (255, 240, 150), 0.7 * (1 - q)))
        glows.append(((cam[0] + 120, cam[1] + 140, cam[2] + 900), 200, (255, 245, 220), 0.8, True))


VARIANTS = {"runner": Runner, "parkour": Parkour}
WORLD = None


def init_worker(variant):
    global WORLD
    WORLD = VARIANTS[variant]()


def sky_strip(world, hy, fo):
    y = np.arange(H * SS)
    e = np.arctan((hy - y) / fo)
    top, mid, hor, below = (np.array(c, float) for c in world.SKY)
    up = smooth(e / 0.9)[:, None]
    lo = smooth(-e / 0.35)[:, None]
    above = np.where(up < 0.5, hor + (mid - hor) * (up * 2), mid + (top - mid) * (up * 2 - 1))
    return np.where((e >= 0)[:, None], above, hor + (below - hor) * lo).astype(np.uint8)


def band_profile():
    """Per-row brightness/desaturation: dim overall, more in the caption band (40-80% height)."""
    y = (np.arange(H) + 0.5) / H
    bump = smooth(1 - np.abs(y - 0.6) / 0.28)
    return (0.93 - 0.2 * bump)[:, None, None], (0.06 + 0.22 * bump)[:, None, None]


BAND = band_profile()


def render(f, world=None):
    world = world or WORLD
    t = f / FPS
    cam, R = world.camera(t)
    fo, cx, cy = world.FOCAL * SS, W * SS / 2, H * SS / 2

    st = world.static
    a, b = np.searchsorted(st["kz"], [cam[2] - 12, cam[2] + world.VIEW + 6])
    fb, glows = Faces(), []
    world.dynamic(t, cam, fb, glows)
    dy = fb.arrays()
    F = {k: np.concatenate([st[k][a:b], dy[k]]) for k in dy}

    rel = F["v"] - cam
    pc = rel @ R.T
    kd = np.linalg.norm(F["key"] - cam, axis=1)
    facing = np.einsum("ij,ij->i", F["n"], rel[:, 0]) < 0
    z = pc[..., 2]
    zc = np.maximum(z, NEAR)
    sx, sy = cx + fo * pc[..., 0] / zc, cy - fo * pc[..., 1] / zc
    allin = (z > NEAR).all(1)
    offscreen = allin & ((sx < 0).all(1) | (sx > W * SS).all(1) | (sy < 0).all(1) | (sy > H * SS).all(1))
    vis = (F["two"] | facing) & (z > NEAR).any(1) & (kd < world.FOG1) & ~offscreen

    nl = F["n"] @ LIGHT
    shade = np.where(F["emit"], 1.0, 0.6 + 0.4 * np.clip(np.where(F["two"], np.abs(nl), nl), 0, 1))
    fog = smooth((kd - world.FOG0) / (world.FOG1 - world.FOG0))[:, None]
    col = F["col"] * shade[:, None] * (1 - fog) + world.FOGCOL * fog
    olc = col * 0.62 * (1 - fog) + world.FOGCOL * fog

    # sky
    hd = R @ np.array([R[2][0], 0, R[2][2]])
    hy = cy - fo * hd[1] / hd[2]
    img = Image.fromarray(np.ascontiguousarray(np.broadcast_to(sky_strip(world, hy, fo)[:, None, :], (H * SS, W * SS, 3))))

    def paste_glows(pre):
        for g in glows:
            if (len(g) > 4) != pre:
                continue
            p = (np.asarray(g[0], float) - cam) @ R.T
            if p[2] < 0.3:
                continue
            r = fo * g[1] / p[2]
            m = glow_mask(min(r, 900))
            if g[3] < 1:
                m = m.point(lambda v, k=g[3]: int(v * k))
            img.paste(Image.new("RGB", m.size, g[2]), (int(cx + fo * p[0] / p[2] - m.size[0] / 2),
                                                       int(cy - fo * p[1] / p[2] - m.size[1] / 2)), m)

    paste_glows(True)
    draw = ImageDraw.Draw(img)
    idx = np.nonzero(vis)[0]
    order = idx[np.lexsort((-kd[idx], F["layer"][idx]))]
    coli, olci = col.astype(int), olc.astype(int)
    for i in order:
        if allin[i]:
            pts = list(zip(sx[i].tolist(), sy[i].tolist()))
        else:  # clip against the near plane (Sutherland-Hodgman)
            q, out = pc[i], []
            for j in range(4):
                p1, p2 = q[j], q[(j + 1) % 4]
                if p1[2] >= NEAR:
                    out.append(p1)
                if (p1[2] >= NEAR) != (p2[2] >= NEAR):
                    out.append(p1 + (p2 - p1) * (NEAR - p1[2]) / (p2[2] - p1[2]))
            if len(out) < 3:
                continue
            pts = [(cx + fo * p[0] / p[2], cy - fo * p[1] / p[2]) for p in out]
        c = tuple(coli[i])
        if F["ol"][i]:
            draw.polygon(pts, fill=c, outline=tuple(olci[i]), width=SS + (1 if kd[i] < 12 else 0))
        else:
            draw.polygon(pts, fill=c)
    paste_glows(False)

    fr = np.asarray(img.reduce(SS), dtype=np.float32)
    k, ds = BAND
    fr = (fr * (1 - ds) + fr.mean(2, keepdims=True) * ds) * k
    return np.clip(fr, 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", choices=VARIANTS, required=True)
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--crf", type=int, default=26)
    args = ap.parse_args()

    t0 = time.time()
    world = VARIANTS[args.variant]()
    # self-check: motion is periodic, so the frame after the last one equals the first
    seam = np.abs(render(0, world).astype(int) - render(NF, world).astype(int)).mean()
    assert seam < 1.0, f"loop seam mismatch: mean abs diff {seam:.2f}"

    ffmpeg = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    cmd = [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264", "-preset", "slow", "-crf", str(args.crf),
           "-maxrate", "1500k", "-bufsize", "3000k", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
           args.output]
    enc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    with Pool(os.cpu_count(), initializer=init_worker, initargs=(args.variant,)) as pool:
        for n, fr in enumerate(pool.imap(render, range(NF), chunksize=4)):
            enc.stdin.write(fr.tobytes())
            if n % 150 == 0:
                print(f"  frame {n}/{NF}", file=sys.stderr)
    enc.stdin.close()
    if enc.wait() != 0:
        sys.exit("ffmpeg failed")
    print(f"{args.output}: {os.path.getsize(args.output) / 1e6:.2f} MB in {time.time() - t0:.1f} s (seam diff {seam:.3f})")


if __name__ == "__main__":
    main()
