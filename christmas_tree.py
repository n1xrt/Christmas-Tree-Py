"""
3D ASCII Christmas Tree animation in terminal (numpy + ANSI TrueColor).
Compatible with Python 3.10 - 3.14+ and NumPy 1.x / 2.x.
Auto-scales density and framing for Termux / HD / Full HD / 2K / 4K.
Run:
    python christmas_tree.py
Exit: Ctrl+C
"""

import math
import shutil
import sys
import time
import numpy as np

TAU = 2.0 * math.pi

# Границы ёлки по высоте и таймлайн анимации (в секундах)
GROUND = -1.15
Y0 = -0.82
Y1 = 1.15
T_GROW = (0.3, 4.5)
T_GARLAND = (5.0, 7.8)
T_BALLS = (8.0, 9.8)
T_LIGHTS = (10.0, 12.0)
T_STAR = 12.2
T_MSG = 13.5

MESSAGE = "MERRY CHRISTMAS 2026"
AUTHOR = "@dwcminh.ascii"

# Цвета (RGB 0..1)
WHITE = (0.95, 0.97, 1.00)
GOLD = (1.00, 0.82, 0.28)
BAUBLE_GOLD = (0.98, 0.78, 0.25)
SILVER = (0.84, 0.88, 0.95)
RED = (0.95, 0.16, 0.18)
BLUE = (0.20, 0.45, 0.95)
PURPLE = (0.64, 0.24, 0.88)
GREEN_BOX = (0.16, 0.72, 0.30)
WARM = (1.00, 0.85, 0.45)
ORANGE = (1.00, 0.48, 0.08)

# Типы частиц
NEEDLE = 0
SNOW = 1
TRUNK = 2
TINSEL = 3
BALL = 4
LIGHT = 5
GIFT = 6
PROP = 7
BEAD = 8

RAMP = " .:-=+*#%@W"
RAMP_CODES = np.array([ord(c) for c in RAMP], dtype=np.int32)

PITCH = 0.16
CAM_DIST = 4.10


def calc_res_scale(cols, rows, aspect):
    eff = min(rows, cols * aspect * 1.15)
    return float(np.clip(eff / 38.0, 0.85, 3.2))


def envelope(y):
    u = np.clip((y - Y0) / (Y1 - Y0), 0.0, 1.0)
    return 0.92 * (1.0 - u) ** 0.85


def unit(v):
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(norm, 1e-8)


def fib_sphere(n):
    i = np.arange(n, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * i / n)
    theta = math.pi * (1.0 + 5.0 ** 0.5) * i
    return np.stack([
        np.sin(phi) * np.cos(theta),
        np.cos(phi),
        np.sin(phi) * np.sin(theta),
    ], axis=1)


class Parts:
    def __init__(self):
        self.pos = []
        self.nrm = []
        self.col = []
        self.kind = []
        self.t0 = []
        self.base = []
        self.centre = []
        self.phase = []
        self.pop = []
        self.solid = []

    def add(self, pos, nrm, col, kind, t0, base=1.0, centre=None, phase=0.0, pop=False, solid=False):
        pos = np.asarray(pos, dtype=np.float64)
        n = len(pos)
        nrm = np.broadcast_to(np.asarray(nrm, dtype=np.float64), (n, 3)).copy()
        col = np.broadcast_to(np.asarray(col, dtype=np.float64), (n, 3)).copy()
        kind_arr = np.broadcast_to(np.asarray(kind, dtype=np.int32), (n,)).copy()
        t0_arr = np.broadcast_to(np.asarray(t0, dtype=np.float64), (n,)).copy()
        base_arr = np.broadcast_to(np.asarray(base, dtype=np.float64), (n,)).copy()
        if centre is None:
            centre_arr = pos.copy()
        else:
            centre_arr = np.broadcast_to(np.asarray(centre, dtype=np.float64), (n, 3)).copy()
        phase_arr = np.broadcast_to(np.asarray(phase, dtype=np.float64), (n,)).copy()
        pop_arr = np.full(n, pop, dtype=bool)
        solid_arr = np.broadcast_to(np.asarray(solid, dtype=bool), (n,)).copy()

        self.pos.append(pos)
        self.nrm.append(nrm)
        self.col.append(col)
        self.kind.append(kind_arr)
        self.t0.append(t0_arr)
        self.base.append(base_arr)
        self.centre.append(centre_arr)
        self.phase.append(phase_arr)
        self.pop.append(pop_arr)
        self.solid.append(solid_arr)

    def pack(self):
        return {
            "pos": np.concatenate(self.pos, axis=0),
            "nrm": unit(np.concatenate(self.nrm, axis=0)),
            "col": np.concatenate(self.col, axis=0),
            "kind": np.concatenate(self.kind, axis=0),
            "t0": np.concatenate(self.t0, axis=0),
            "base": np.concatenate(self.base, axis=0),
            "centre": np.concatenate(self.centre, axis=0),
            "phase": np.concatenate(self.phase, axis=0),
            "pop": np.concatenate(self.pop, axis=0),
            "solid": np.concatenate(self.solid, axis=0),
        }


def grow_time(y):
    return T_GROW[0] + (T_GROW[1] - T_GROW[0]) * np.clip((y - GROUND) / (Y1 - GROUND), 0.0, 1.0)


def build(res_scale=1.0):
    rng = np.random.default_rng(7)
    q = Parts()
    tips = []
    density = float(np.clip(res_scale ** 0.9, 1.0, 2.6))

    # 1. Ветки и хвоя (число ярусов и густота масштабируются под разрешение)
    n_whorls = int(26 + 12 * np.clip(res_scale - 1.0, 0.0, 1.3))
    for i, y in enumerate(np.linspace(Y0 + 0.02, Y1 - 0.06, n_whorls)):
        u = (y - Y0) / (Y1 - Y0)
        R = envelope(y) + 0.05
        nb = int((7 + 13 * (1 - u)) * (0.85 + 0.20 * density))
        for b in range(nb):
            a = TAU * (b + 0.5 * rng.random()) / nb + i * 0.77
            L = R * rng.uniform(0.85, 1.08)
            n = int((28 + 260 * L) * density)
            s = rng.random(n) ** 0.65
            d = np.array([math.cos(a), 0.0, math.sin(a)])
            side = np.array([-math.sin(a), 0.0, math.cos(a)])
            spread = (0.025 + 0.095 * s) * rng.normal(0, 1, n)
            sl = s * L
            p = d * sl[:, None] + side * spread[:, None]
            p[:, 1] = y + 0.06 * sl - 0.20 * sl ** 2 + 0.012 * rng.normal(0, 1, n)
            nrm = unit(d * 0.75 + np.array([0.0, 0.55, 0.0]) + 0.3 * rng.normal(0, 1, (n, 3)))
            ao = (0.30 + 0.70 * s ** 1.3) * rng.uniform(0.75, 1.1, n)
            snow = (s > 0.48) & (rng.random(n) < 0.075 * s) & (nrm[:, 1] > 0.48)
            green = np.array([0.10, 0.48, 0.18]) + np.array([0.12, 0.38, 0.14]) * rng.random((n, 1))
            q.add(p, nrm, np.where(snow[:, None], WHITE, green), np.where(snow, SNOW, NEEDLE),
                  grow_time(y) + 0.45 * s, base=np.where(snow, 1.0, ao))
            tl = 0.93 * L
            tips.append(d * tl + [0.0, y + 0.06 * tl - 0.20 * tl ** 2, 0.0])

    # 2. Плотный внутренний конус хвои (чтобы ёлка не просвечивала на 2K/FHD)
    m = int(8500 * density)
    y = Y0 + (Y1 - 0.08 - Y0) * rng.random(m)
    phi = rng.random(m) * TAU
    out = np.stack([np.cos(phi), np.full(m, 0.3), np.sin(phi)], 1)
    r = (0.50 + 0.20 * rng.random(m)) * envelope(y)
    q.add(np.stack([np.cos(phi) * r, y, np.sin(phi) * r], 1), out, (0.08, 0.36, 0.14), NEEDLE, grow_time(y),
          base=0.68, solid=True)

    # 3. Ствол с фактурой коры
    m = int(1700 * density)
    y, phi = GROUND + rng.random(m) * (Y0 + 0.12 - GROUND), rng.random(m) * TAU
    n = np.stack([np.cos(phi), np.zeros(m), np.sin(phi)], 1)
    bark = 0.72 + 0.28 * np.sign(np.sin(phi * 30 + y * 5))
    q.add(n * 0.085 + np.stack([np.zeros(m), y, np.zeros(m)], 1), n, np.array([0.44, 0.27, 0.15]) * bark[:, None],
          TRUNK, grow_time(y), solid=True)

    # 4. Волнистый снежный покров вокруг ёлки и подарков
    m = int(4200 * density)
    r_g = 0.10 + 1.65 * (rng.random(m) ** 0.62)
    phi_g = rng.random(m) * TAU
    xg = np.cos(phi_g) * r_g
    zg = np.sin(phi_g) * r_g
    yg = GROUND - 0.012 + 0.018 * np.sin(xg * 2.8) * np.cos(zg * 2.8)
    fade = np.clip(1.18 - r_g / 1.75, 0.20, 1.0)
    snow_tint = np.array([0.76, 0.84, 0.98]) + 0.08 * rng.random((m, 1))
    q.add(
        np.stack([xg, yg, zg], axis=1),
        np.array([0.0, 1.0, 0.0]),
        snow_tint,
        SNOW,
        T_GROW[0] + 0.15 + 0.9 * (r_g / 1.75),
        base=0.72 * fade,
    )

    # 5. Золотая мишура
    n_tinsel = int(2800 * density)
    u = np.linspace(0, 1, n_tinsel)
    turns = 3.8
    yg = Y0 + 0.14 + (Y1 - Y0 - 0.44) * u
    ag = TAU * turns * u + 0.9
    swag = -0.068 * np.abs(np.sin(ag * 2.5))
    rg = envelope(yg) + 0.075
    line = np.stack([np.cos(ag) * rg, yg + swag, np.sin(ag) * rg], 1)
    for _ in range(4):
        nrm = np.stack([np.cos(ag), np.full_like(u, 0.3), np.sin(ag)], 1) + 0.55 * rng.normal(0, 1, (len(u), 3))
        q.add(line + 0.016 * rng.normal(0, 1, line.shape), nrm, GOLD, TINSEL,
              T_GARLAND[0] + u * (T_GARLAND[1] - T_GARLAND[0]), phase=rng.random(len(u)) * TAU)

    # 6. Вторая гирлянда из красно-серебряных бус
    n_beads = 95
    u_b = np.linspace(0.03, 0.96, n_beads)
    yb = Y0 + 0.18 + (Y1 - Y0 - 0.48) * u_b
    ab = TAU * 3.2 * u_b + 0.9 + math.pi
    swag_b = -0.055 * np.abs(np.sin(ab * 2.0))
    rb = envelope(yb) + 0.085
    bead_sphere = fib_sphere(int(24 * density))
    for k, (px, py, pz, uk) in enumerate(zip(np.cos(ab) * rb, yb + swag_b, np.sin(ab) * rb, u_b)):
        c = np.array([px, py, pz])
        bcol = RED if k % 3 != 2 else SILVER
        q.add(c + bead_sphere * 0.022, bead_sphere, bcol, BEAD,
              T_GARLAND[0] + 0.2 + uk * (T_GARLAND[1] - T_GARLAND[0]),
              centre=c, phase=k * 0.4, pop=True, solid=True)

    # 7. Елочные шары + золотые колпачки
    sphere = fib_sphere(int(180 * density))
    cap = fib_sphere(int(28 * density))
    palette = (RED, BAUBLE_GOLD, SILVER, BLUE)
    for k in range(38):
        u = (k + rng.random() * 0.7) / 38
        y = Y0 + 0.07 + u * (Y1 - Y0 - 0.36)
        a = k * 2.39996 + rng.random() * 0.35
        c = np.array([math.cos(a), 0.0, math.sin(a)]) * (envelope(y) + 0.02) + [0.0, y - 0.03, 0.0]
        rad = 0.060 + 0.032 * (1 - u)
        col = palette[k % len(palette)]
        t_ball = T_BALLS[0] + rng.random() * (T_BALLS[1] - T_BALLS[0])
        q.add(c + sphere * rad, sphere, col, BALL, t_ball, centre=c, pop=True, solid=True)
        q.add(c + [0.0, rad * 1.02, 0.0] + cap * (rad * 0.28), cap, GOLD, BALL, t_ball,
              centre=c, pop=True, solid=True)

    # 8. Огоньки гирлянды
    tips = np.array(tips)
    n_bulbs = min(len(tips), int(165 * (0.85 + 0.25 * density)))
    pick = rng.choice(len(tips), n_bulbs, replace=False)
    bulb = fib_sphere(int(18 * density))
    light_t0 = T_LIGHTS[0] + rng.random(len(pick)) * (T_LIGHTS[1] - T_LIGHTS[0])
    light_pos = tips[pick]
    light_col = np.empty((len(pick), 3), dtype=np.float64)
    light_phase = rng.random(len(pick)) * TAU
    for i, (c, t0, ph) in enumerate(zip(light_pos, light_t0, light_phase)):
        r_pick = rng.random()
        if r_pick < 0.72:
            col = WARM
        elif r_pick < 0.88:
            col = (1.0, 0.96, 0.86)
        else:
            col = (1.0, 0.55, 0.38)
        light_col[i] = col
        q.add(c + bulb * 0.032, bulb, col, LIGHT, t0, centre=c, phase=ph, solid=True)

    # 9. Подарки (включая двухъярусный)
    gifts = [
        (0.30, 1.12, 0.32, 0.24, 0.28, 0.4, RED, GOLD, 0.0),
        (0.30, 1.12, 0.20, 0.15, 0.19, 0.9, GOLD, RED, 0.24),
        (1.45, 1.18, 0.28, 0.30, 0.26, 0.8, BLUE, SILVER, 0.0),
        (2.60, 1.10, 0.34, 0.18, 0.26, 1.0, GOLD, RED, 0.0),
        (3.65, 1.18, 0.25, 0.26, 0.25, 0.2, PURPLE, GOLD, 0.0),
        (4.65, 1.12, 0.30, 0.22, 0.30, 0.1, GREEN_BOX, RED, 0.0),
        (5.55, 1.24, 0.24, 0.25, 0.22, 0.6, RED, SILVER, 0.0),
        (0.90, 1.32, 0.22, 0.16, 0.22, 1.2, BLUE, GOLD, 0.0),
    ]
    loop = fib_sphere(int(80 * density))
    for g, (a, dist, w, h, d, rot, body, rib, y_off) in enumerate(gifts):
        areas = np.array([w * d, h * d, h * d, h * w, h * w])
        m = int(6200 * density * areas.sum())
        face = rng.choice(5, m, p=areas / areas.sum())
        fa, fb = rng.random(m) - 0.5, rng.random(m) - 0.5
        lx = np.select([face == 0, face == 1, face == 2], [fa * w, np.full(m, w / 2), np.full(m, -w / 2)], fa * w)
        ly = np.where(face == 0, h, (fb + 0.5) * h)
        lz = np.select([face == 0, face <= 2, face == 3], [fb * d, fa * d, np.full(m, d / 2)], np.full(m, -d / 2))
        n = np.array([[0, 1, 0], [1, 0, 0], [-1, 0, 0], [0, 0, 1], [0, 0, -1.0]])[face]
        on_x, on_z = np.abs(lx) < 0.024, np.abs(lz) < 0.024
        ribbon = np.select([face == 0, face <= 2], [on_x | on_z, on_z], on_x)
        bow = np.concatenate([loop * [0.05, 0.03, 0.025] + [sx * 0.045, h + 0.025, 0] for sx in (-1, 1)])
        bow_n = unit(np.concatenate([loop, loop]))
        pts_local = np.concatenate([np.stack([lx, ly, lz], 1), bow], 0)
        nrm_local = np.concatenate([n, bow_n], 0)
        is_rib = np.concatenate([ribbon, np.ones(len(bow), dtype=bool)])

        cr, sr = math.cos(rot), math.sin(rot)
        rot_m = np.array([[cr, 0.0, sr], [0.0, 1.0, 0.0], [-sr, 0.0, cr]])
        centre = np.array([math.cos(a) * dist, GROUND + y_off, math.sin(a) * dist])
        pts_world = pts_local @ rot_m.T + centre
        nrm_world = nrm_local @ rot_m.T
        cols = np.where(is_rib[:, None], rib, body)
        q.add(pts_world, nrm_world, cols, GIFT, T_GROW[0] + 0.4 + g * 0.22,
              centre=centre, pop=True, solid=True)

    # 10. Снеговик (деталь для широкого 16:9 кадра)
    sm_a, sm_dist = 2.15, 1.56
    sm_centre = np.array([math.cos(sm_a) * sm_dist, GROUND, math.sin(sm_a) * sm_dist])
    sm_rot = -sm_a + 0.55
    cr, sr = math.cos(sm_rot), math.sin(sm_rot)
    sm_mat = np.array([[cr, 0.0, sr], [0.0, 1.0, 0.0], [-sr, 0.0, cr]])
    sm_t0 = T_GROW[0] + 1.8
    sm_pts, sm_nrm, sm_col = [], [], []

    def add_sm(pts_l, nrm_l, col_l):
        pts_arr = np.asarray(pts_l, dtype=np.float64)
        n_pts = len(pts_arr)
        nrm_arr = np.broadcast_to(np.asarray(nrm_l, dtype=np.float64), (n_pts, 3))
        col_arr = np.broadcast_to(np.asarray(col_l, dtype=np.float64), (n_pts, 3))
        sm_pts.append(pts_arr @ sm_mat.T + sm_centre)
        sm_nrm.append(nrm_arr @ sm_mat.T)
        sm_col.append(col_arr)

    s_big = fib_sphere(int(260 * density))
    s_mid = fib_sphere(int(190 * density))
    s_hd = fib_sphere(int(140 * density))
    s_dot = fib_sphere(int(24 * density))
    add_sm(s_big * [0.21, 0.17, 0.21] + [0.0, 0.16, 0.0], s_big, WHITE)
    add_sm(s_mid * [0.15, 0.14, 0.15] + [0.0, 0.43, 0.0], s_mid, WHITE)
    add_sm(s_hd * 0.11 + [0.0, 0.65, 0.0], s_hd, WHITE)
    # Шарф
    th_sc = np.linspace(0, TAU, int(120 * density))
    sc_pts = np.stack([np.cos(th_sc) * 0.115, np.full_like(th_sc, 0.55), np.sin(th_sc) * 0.115], 1)
    add_sm(sc_pts + 0.012 * rng.normal(0, 1, sc_pts.shape), unit(sc_pts - [0.0, 0.55, 0.0]), RED)
    tail_y = np.linspace(0.41, 0.55, int(45 * density))
    tail_pts = np.stack([0.07 + 0.012 * rng.normal(0, 1, len(tail_y)), tail_y,
                         np.full_like(tail_y, 0.125)], 1)
    add_sm(tail_pts, np.array([0.0, 0.2, 1.0]), RED)
    # Нос-морковка, глаза, пуговицы
    nz = np.linspace(0.10, 0.21, int(40 * density))
    nr = (1.0 - (nz - 0.10) / 0.12) * 0.022
    na = rng.random(len(nz)) * TAU
    add_sm(np.stack([np.cos(na) * nr, 0.65 + np.sin(na) * nr, nz], 1), np.array([0.0, 0.3, 1.0]), ORANGE)
    coal = (0.16, 0.16, 0.22)
    for ex in (-0.04, 0.04):
        add_sm(s_dot * 0.016 + [ex, 0.69, 0.102], s_dot, coal)
    for by_b in (0.37, 0.43, 0.49):
        add_sm(s_dot * 0.016 + [0.0, by_b, 0.148], s_dot, coal)
    # Цилиндр со шляпной лентой
    hat_c = (0.20, 0.20, 0.26)
    m_brim = int(140 * density)
    br_r = 0.06 + 0.09 * np.sqrt(rng.random(m_brim))
    br_a = rng.random(m_brim) * TAU
    add_sm(np.stack([np.cos(br_a) * br_r, np.full(m_brim, 0.755), np.sin(br_a) * br_r], 1),
           np.array([0.0, 1.0, 0.0]), hat_c)
    m_cr = int(200 * density)
    cr_y = 0.755 + 0.14 * rng.random(m_cr)
    cr_a = rng.random(m_cr) * TAU
    cr_col = np.where((cr_y < 0.79)[:, None], RED, hat_c)
    add_sm(np.stack([np.cos(cr_a) * 0.085, cr_y, np.sin(cr_a) * 0.085], 1),
           np.stack([np.cos(cr_a), np.zeros(m_cr), np.sin(cr_a)], 1), cr_col)
    q.add(np.concatenate(sm_pts, 0), np.concatenate(sm_nrm, 0), np.concatenate(sm_col, 0),
          PROP, sm_t0, centre=sm_centre, pop=True, solid=True)

    # 11. Уличный рождественский фонарь на противоположной стороне
    lp_a, lp_dist = 5.30, 1.60
    lp_centre = np.array([math.cos(lp_a) * lp_dist, GROUND, math.sin(lp_a) * lp_dist])
    iron = (0.24, 0.27, 0.34)
    m_pole = int(320 * density)
    py_p = rng.random(m_pole) * 0.94
    pa_p = rng.random(m_pole) * TAU
    pr_p = np.where(py_p < 0.10, 0.065 - 0.35 * py_p, 0.024)
    pole_pts = np.stack([np.cos(pa_p) * pr_p, py_p, np.sin(pa_p) * pr_p], 1) + lp_centre
    pole_nrm = np.stack([np.cos(pa_p), np.full(m_pole, 0.1), np.sin(pa_p)], 1)
    q.add(pole_pts, pole_nrm, iron, PROP, T_GROW[0] + 2.1, centre=lp_centre, pop=True, solid=True)
    # Крышка фонаря со снегом
    cap_s = fib_sphere(int(120 * density))
    cap_c = lp_centre + [0.0, 0.97, 0.0]
    q.add(cap_c + cap_s * [0.095, 0.04, 0.095], cap_s,
          np.where((cap_s[:, 1] > 0.25)[:, None], WHITE, iron),
          PROP, T_GROW[0] + 2.1, centre=lp_centre, pop=True, solid=True)
    # Тёплое пламя внутри фонаря
    lamp_c = lp_centre + [0.0, 0.89, 0.0]
    lamp_b = fib_sphere(int(48 * density))
    q.add(lamp_c + lamp_b * 0.055, lamp_b, WARM, LIGHT, T_GROW[0] + 2.2,
          centre=lp_centre, phase=1.1, pop=True, solid=True)

    # Добавляем фонарь в общий массив источников света для гало
    light_pos = np.vstack([light_pos, lamp_c[None, :]])
    light_t0 = np.append(light_t0, T_GROW[0] + 2.2)
    light_col = np.vstack([light_col, np.array([WARM])])
    light_phase = np.append(light_phase, 1.1)

    return q.pack(), (light_pos, light_t0, light_col, light_phase)


def build_bg():
    rng = np.random.default_rng(42)
    n_snow = 1100
    x = rng.random(n_snow)
    y = rng.random(n_snow)
    speed = rng.uniform(0.03, 0.11, n_snow)
    phase = rng.uniform(0, TAU, n_snow)
    glyph = rng.choice([ord("."), ord("."), ord("-"), ord("+"), ord("*")], n_snow, p=[0.45, 0.25, 0.15, 0.10, 0.05])
    bright = rng.uniform(0.22, 0.65, n_snow)

    n_sky = 140
    sx = rng.random(n_sky)
    sy = rng.uniform(0.02, 0.56, n_sky)
    sp = rng.uniform(0, TAU, n_sky)
    sb = rng.uniform(0.25, 0.72, n_sky)
    sg = rng.choice([ord("."), ord("+"), ord("*")], n_sky, p=[0.60, 0.28, 0.12])
    return (x, y, speed, phase, glyph, bright), (sx, sy, sp, sb, sg)


def project(pts, cols, rows, aspect, yaw=0.0):
    cy, sy = math.cos(yaw), math.sin(yaw)
    x = pts[:, 0] * cy - pts[:, 2] * sy
    z = pts[:, 0] * sy + pts[:, 2] * cy
    y = pts[:, 1]

    cp, sp = math.cos(PITCH), math.sin(PITCH)
    yr = y * cp - z * sp
    zr = y * sp + z * cp

    depth = CAM_DIST + zr
    scale = min(rows * 1.12, cols * aspect * 1.15) / np.maximum(depth, 0.4)
    sx = cols * 0.5 + x * scale / aspect
    sy_scr = rows * 0.465 - yr * scale
    return sx, sy_scr, depth


def put(char, col, y, x, ch, tint, power):
    if 0 <= y < char.shape[0] and 0 <= x < char.shape[1]:
        char[y, x] = ord(ch)
        col[y, x] = np.clip(np.asarray(tint, dtype=np.float64) * power, 0.0, 1.0)


def point_in_poly(px, py, poly):
    res = np.zeros_like(px, dtype=bool)
    for i in range(len(poly)):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % len(poly)]
        res ^= ((y1 > py) != (y2 > py)) & (px < (x2 - x1) * (py - y1) / (y2 - y1 + 1e-12) + x1)
    return res


def draw_moon(char, col, cols, rows, aspect, t):
    if cols * aspect < rows * 1.15:
        return
    cx = int(cols * 0.86)
    cy = int(rows * 0.15)
    mr = max(2.2, min(rows * 0.065, cols * aspect * 0.045))
    rx = int(math.ceil(mr / aspect)) + 1
    ry = int(math.ceil(mr)) + 1
    y0, y1 = max(0, cy - ry), min(rows, cy + ry + 1)
    x0, x1 = max(0, cx - rx), min(cols, cx + rx + 1)
    if y0 >= y1 or x0 >= x1:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1]
    dx = (xx - cx) * aspect
    dy = yy - cy
    d1 = np.hypot(dx, dy)
    d2 = np.hypot(dx - 0.48 * mr, dy + 0.12 * mr)
    mask = (d1 <= mr) & (d2 > 0.84 * mr)
    shade = np.clip(0.55 + 0.45 * (1.0 - d1 / max(mr, 1e-6)) + 0.04 * math.sin(t * 0.8), 0.2, 1.0)
    moon_ramp = np.array([ord(c) for c in " .:+*#@"], dtype=np.int32)
    idx = np.clip((shade * (len(moon_ramp) - 1)).astype(np.int32), 1, len(moon_ramp) - 1)
    char[y0:y1, x0:x1] = np.where(mask, moon_ramp[idx], char[y0:y1, x0:x1])
    moon_tint = np.array([0.96, 0.94, 0.82])
    col[y0:y1, x0:x1] = np.where(
        mask[:, :, None],
        np.clip(moon_tint[None, None, :] * shade[:, :, None], 0.0, 1.0),
        col[y0:y1, x0:x1],
    )


def star(char, col, cx, cy, size, t, power, cell, flash=0.0):
    tint = np.array(GOLD) + (1.0 - np.array(GOLD)) * flash
    power = power * (1.0 + 1.6 * flash)
    for k in range(8):
        ang = k * TAU / 8 + 0.10 * math.sin(t * 0.7)
        if math.sin(ang) < -0.3:
            continue
        reach = size * (2.1 + 0.5 * math.sin(t * 3 + k * 1.3)) * (1.0 if k % 2 == 0 else 0.7)
        ch = "-/|\\"[int(round((math.degrees(ang) % 180) / 45)) % 4]
        for s in np.arange(size * 1.1, reach, 0.5):
            y, x = int(round(cy - math.sin(ang) * s)), int(round(cx + math.cos(ang) * s / cell))
            if 0 <= y < char.shape[0] and 0 <= x < char.shape[1] and col[y, x].max() < 0.25:
                put(char, col, y, x, ch, tint, power * 0.6 * (1 - s / reach))

    poly = []
    for k in range(10):
        ang = -math.pi / 2 + k * TAU / 10 + 0.08 * math.sin(t * 0.7)
        r = size if k % 2 == 0 else size * 0.42
        poly.append((cx + math.cos(ang) * r / cell, cy + math.sin(ang) * r))

    rx = int(math.ceil(size / cell)) + 1
    ry = int(math.ceil(size)) + 1
    y0, y1 = max(0, cy - ry), min(char.shape[0], cy + ry + 1)
    x0, x1 = max(0, cx - rx), min(char.shape[1], cx + rx + 1)
    if y0 < y1 and x0 < x1:
        yy, xx = np.mgrid[y0:y1, x0:x1]
        mask = point_in_poly(xx.astype(np.float64), yy.astype(np.float64), poly)
        dist = np.hypot((xx - cx) * cell, yy - cy) / max(size, 1e-6)
        bright = np.clip(power * (1.15 - 0.35 * dist), 0.2, 1.2)
        char[y0:y1, x0:x1] = np.where(mask, ord("#"), char[y0:y1, x0:x1])
        core = mask & (dist < 0.42)
        char[y0:y1, x0:x1] = np.where(core, ord("@"), char[y0:y1, x0:x1])
        col[y0:y1, x0:x1] = np.where(
            mask[:, :, None],
            np.clip(tint[None, None, :] * bright[:, :, None], 0.0, 1.0),
            col[y0:y1, x0:x1],
        )


def frame(scene, bg, light_data, t, cols, rows, aspect, res_scale):
    char = np.zeros((rows, cols), dtype=np.int32)
    col = np.zeros((rows, cols, 3), dtype=np.float64)

    snow_bg, sky_bg = bg
    # 1. Мерцающие звёзды неба и полумесяц (для широких экранов)
    sx_n, sy_n, s_ph, s_br, s_gl = sky_bg
    n_sky = min(len(sx_n), max(25, (cols * rows) // 110))
    pulse = 0.55 + 0.45 * np.sin(t * 2.1 + s_ph[:n_sky])
    ix_s = np.clip((sx_n[:n_sky] * cols).astype(np.int32), 0, cols - 1)
    iy_s = np.clip((sy_n[:n_sky] * rows).astype(np.int32), 0, rows - 1)
    char[iy_s, ix_s] = s_gl[:n_sky]
    col[iy_s, ix_s] = np.array([0.82, 0.86, 1.00]) * (s_br[:n_sky] * pulse)[:, None]
    draw_moon(char, col, cols, rows, aspect, t)

    # 2. Падающий снег (плотность адаптируется под HD / FHD / 2K / 4K)
    bx, by, bspeed, bphase, bglyph, bbright = snow_bg
    n_bg = min(len(bx), max(140, (cols * rows) // 16))
    y_now = ((by[:n_bg] + t * bspeed[:n_bg]) % 1.0) * rows
    x_now = ((bx[:n_bg] + 0.016 * np.sin(t * 0.9 + bphase[:n_bg])) % 1.0) * cols
    ix_bg = np.clip(x_now.astype(np.int32), 0, cols - 1)
    iy_bg = np.clip(y_now.astype(np.int32), 0, rows - 1)
    char[iy_bg, ix_bg] = bglyph[:n_bg]
    col[iy_bg, ix_bg] = np.array([0.78, 0.85, 0.98]) * bbright[:n_bg, None]

    # 3. Активные 3D-точки
    t0 = scene["t0"]
    visible = t >= t0
    pts = scene["pos"][visible].copy()
    nrm = scene["nrm"][visible].copy()
    base_col = scene["col"][visible].copy()
    kind = scene["kind"][visible]
    t0_v = t0[visible]
    base_ao = scene["base"][visible]
    centre = scene["centre"][visible]
    phase = scene["phase"][visible]
    pop = scene["pop"][visible]
    solid_v = scene["solid"][visible]

    age = t - t0_v
    if np.any(pop):
        s_pop = np.clip(age[pop] / 0.35, 0.0, 1.0)
        scale_pop = 1.0 - (1.0 - s_pop) ** 3
        pts[pop] = centre[pop] + (pts[pop] - centre[pop]) * scale_pop[:, None]

    yaw = t * 0.32
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(PITCH), math.sin(PITCH)
    nx = nrm[:, 0] * cy - nrm[:, 2] * sy
    nz = nrm[:, 0] * sy + nrm[:, 2] * cy
    ny = nrm[:, 1]
    nrm_rot = np.stack([nx, ny * cp - nz * sp, ny * sp + nz * cp], axis=1)

    sx, sy_scr, depth = project(pts, cols, rows, aspect, yaw=yaw)
    ix = np.round(sx).astype(np.int32)
    iy = np.round(sy_scr).astype(np.int32)
    near = (ix >= -2) & (ix < cols + 2) & (iy >= -2) & (iy < rows + 2)

    ix = ix[near]
    iy = iy[near]
    depth = depth[near]
    nrm_rot = nrm_rot[near]
    base_col = base_col[near]
    kind = kind[near]
    base_ao = base_ao[near]
    phase = phase[near]
    solid_v = solid_v[near]

    light_dir = np.array([0.45, 0.65, -0.60])
    light_dir /= np.linalg.norm(light_dir)
    diff = np.clip((nrm_rot * light_dir).sum(axis=1), 0.0, 1.0)
    lum = (0.30 + 0.70 * diff) * base_ao

    lum = np.where(kind == TINSEL, lum + 0.45 * np.maximum(0.0, np.sin(t * 5.0 + phase)), lum)
    spec = np.clip(nrm_rot[:, 2] * -0.7 + nrm_rot[:, 1] * 0.7, 0.0, 1.0) ** 5
    lum = np.where((kind == BALL) | (kind == BEAD), lum + 0.70 * spec, lum)
    twinkle = 0.65 + 0.55 * np.sin(t * 4.5 + phase)
    lum = np.where(kind == LIGHT, 1.15 * twinkle, lum)

    lum = np.clip(lum, 0.10, 1.25)
    ramp_idx = np.clip((lum * (len(RAMP) - 1)).astype(np.int32), 1, len(RAMP) - 1)
    glyphs = RAMP_CODES[ramp_idx]
    final_col = np.clip(base_col * lum[:, None], 0.0, 1.0)

    # Сплэттинг твёрдых поверхностей для Full HD / 2K / 4K (убирает просветы)
    if res_scale >= 1.30 and np.any(solid_v):
        sx_s = ix[solid_v]
        sy_s = iy[solid_v]
        d_s = depth[solid_v] + 0.025
        g_s = glyphs[solid_v]
        c_s = final_col[solid_v]
        offsets = [(1, 0)]
        if res_scale >= 1.95:
            offsets.append((0, 1))
        if res_scale >= 2.70:
            offsets.append((1, 1))
        ex_ix, ex_iy, ex_d, ex_g, ex_c = [ix], [iy], [depth], [glyphs], [final_col]
        for dx, dy in offsets:
            ex_ix.append(sx_s + dx)
            ex_iy.append(sy_s + dy)
            ex_d.append(d_s)
            ex_g.append(g_s)
            ex_c.append(c_s)
        ix = np.concatenate(ex_ix)
        iy = np.concatenate(ex_iy)
        depth = np.concatenate(ex_d)
        glyphs = np.concatenate(ex_g)
        final_col = np.concatenate(ex_c)

    ok = (ix >= 0) & (ix < cols) & (iy >= 0) & (iy < rows)
    ix, iy, depth, glyphs, final_col = ix[ok], iy[ok], depth[ok], glyphs[ok], final_col[ok]

    order = np.argsort(-depth)
    char[iy[order], ix[order]] = glyphs[order]
    col[iy[order], ix[order]] = final_col[order]

    # 4. Мягкое тёплое гало вокруг зажжённых лампочек на FHD/2K/4K
    light_pos, light_t0, light_col, light_phase = light_data
    lit = t >= light_t0
    if res_scale >= 1.25 and np.any(lit):
        lx, ly, _ = project(light_pos[lit], cols, rows, aspect, yaw=yaw)
        ix_l = np.round(lx).astype(np.int32)
        iy_l = np.round(ly).astype(np.int32)
        tw_l = 0.65 + 0.55 * np.sin(t * 4.5 + light_phase[lit])
        lc_l = light_col[lit]
        for xl, yl, tw, lc in zip(ix_l, iy_l, tw_l, lc_l):
            if tw < 0.72:
                continue
            for dx in (-1, 1):
                gx, gy = int(xl + dx), int(yl)
                if 0 <= gx < cols and 0 <= gy < rows and char[gy, gx] == 0:
                    put(char, col, gy, gx, ".", lc, 0.38 * tw)

    # 5. Звезда на верхушке
    if t >= T_GROW[1]:
        on = float(t >= T_STAR)
        pop_star = min(1.0, (t - T_GROW[1]) / 0.45)
        flash = float(np.clip(1.0 - (t - T_STAR) / 1.0, 0.0, 1.0) ** 2) if on else 0.0
        tx, ty, _ = project(np.array([[0.0, Y1 + 0.09, 0.0]]), cols, rows, aspect, yaw=yaw)
        base_star = max(1.4, min(rows, cols * aspect) * 0.044)
        star_size = base_star * pop_star * (0.55 + 0.45 * on) * (1.0 + 0.05 * math.sin(t * 4))
        star_power = 0.42 + 0.58 * on
        star(char, col, int(round(tx[0])), int(round(ty[0])), star_size, t, star_power, aspect, flash=flash)

    # 6. Праздничная надпись внизу
    if t > T_MSG and cols >= len(MESSAGE) + 2:
        banner = f"* +  {MESSAGE}  + *" if cols >= len(MESSAGE) + 14 else MESSAGE
        row = max(2, rows - 2)
        x0 = (cols - len(banner)) // 2
        shown = min(len(banner), int((t - T_MSG) * 14))
        if shown > 0:
            char[row - 1:min(rows, row + 2), max(x0 - 3, 0):min(cols, x0 + shown + 3)] = 0
            for i, ch in enumerate(banner[:shown]):
                if ch != " ":
                    tint = (RED, GOLD, GREEN_BOX)[(i // 2 + int(t * 1.5)) % 3]
                    put(char, col, row, x0 + i, ch, tint, 0.85 + 0.25 * math.sin(t * 5 + i))

    lights_on = int(np.count_nonzero(lit))
    info = {
        "rotation": math.degrees(yaw) % 360.0,
        "lights": lights_on,
        "letters": int((char > 0).sum()),
        "cols": cols,
        "rows": rows,
    }
    return char, col, info


def render_ansi(char, col, t, info):
    rgb = (np.clip(col, 0.0, 1.0) * 255).astype(np.uint8)
    rows, cols = char.shape
    char_list = char.tolist()
    rgb_list = rgb.tolist()
    lines = ["\x1b[H"]
    for y in range(rows):
        row_chars = char_list[y]
        row_rgb = rgb_list[y]
        out = []
        last_rgb = None
        for x in range(cols):
            c = row_chars[x]
            if c < 32:
                out.append(" ")
            else:
                r, g, b = row_rgb[x]
                cur_rgb = (r, g, b)
                if cur_rgb != last_rgb:
                    out.append(f"\x1b[38;2;{r};{g};{b}m")
                    last_rgb = cur_rgb
                out.append(chr(c))
        lines.append("".join(out) + "\x1b[0m\x1b[K")

    hud1_txt = f"{AUTHOR}  t {t:05.2f}s"
    hud2_txt = (
        f"rot {info['rotation']:06.2f}°  lights {info['lights']}  "
        f"letters {info['letters']:,}  {info['cols']}x{info['rows']}  [Ctrl+C exit]"
    )
    if len(hud1_txt) <= cols:
        split = len(AUTHOR)
        hud1 = (
            f"\x1b[38;2;176;168;196m{hud1_txt[:split]}\x1b[0m"
            f"\x1b[38;2;255;196;90m{hud1_txt[split:]}\x1b[0m\x1b[K"
        )
    else:
        hud1 = f"\x1b[38;2;176;168;196m{hud1_txt[:cols]}\x1b[0m\x1b[K"
    hud2 = f"\x1b[38;2;96;104;122m{hud2_txt[:cols]}\x1b[0m\x1b[K"
    lines.append(hud1)
    lines.append(hud2)
    return "\n".join(lines)


def enable_win_vt():
    if sys.platform != "win32":
        return
    try:
        import ctypes
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-11)
        mode = ctypes.c_uint32()
        if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            kernel32.SetConsoleMode(handle, mode.value | 0x0004)
    except Exception:
        pass


def main():
    enable_win_vt()
    aspect = 0.5  # Соотношение ширины к высоте символа в терминале
    term = shutil.get_terminal_size((120, 38))
    cur_scale = calc_res_scale(max(30, term.columns), max(16, term.lines - 3), aspect)
    scene, light_data = build(cur_scale)
    bg = build_bg()

    sys.stdout.write("\x1b[?25l\x1b[2J")
    sys.stdout.flush()
    t0_wall = time.perf_counter()
    fps = 24.0
    frame_dt = 1.0 / fps
    prev_size = (0, 0)

    try:
        while True:
            loop_start = time.perf_counter()
            t = loop_start - t0_wall
            term = shutil.get_terminal_size((120, 38))
            cols = max(30, term.columns)
            rows = max(16, term.lines - 3)

            if (cols, rows) != prev_size:
                sys.stdout.write("\x1b[2J")
                prev_size = (cols, rows)
                new_scale = calc_res_scale(cols, rows, aspect)
                if abs(new_scale - cur_scale) > 0.35:
                    cur_scale = new_scale
                    scene, light_data = build(cur_scale)

            char, col, info = frame(scene, bg, light_data, t, cols, rows, aspect, cur_scale)
            sys.stdout.write(render_ansi(char, col, t, info))
            sys.stdout.flush()

            elapsed = time.perf_counter() - loop_start
            if elapsed < frame_dt:
                time.sleep(frame_dt - elapsed)
    except KeyboardInterrupt:
        pass
    finally:
        sys.stdout.write("\x1b[0m\x1b[?25h\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
