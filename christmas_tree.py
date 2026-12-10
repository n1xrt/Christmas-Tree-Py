"""
3D ASCII Christmas Tree animation in terminal (numpy + ANSI TrueColor).
Run in Termux:
    pkg install python-numpy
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
SILVER = (0.82, 0.86, 0.92)
RED = (0.95, 0.16, 0.18)
BLUE = (0.20, 0.45, 0.95)
GREEN_BOX = (0.16, 0.72, 0.30)
WARM = (1.00, 0.85, 0.45)

# Типы частиц
NEEDLE = 0
SNOW = 1
TRUNK = 2
TINSEL = 3
BALL = 4
LIGHT = 5
GIFT = 6

RAMP = " .:-=+*#%@W"
RAMP_CODES = np.array([ord(c) for c in RAMP], dtype=np.int32)


def envelope(y):
    u = np.clip((y - Y0) / (Y1 - Y0), 0.0, 1.0)
    return 0.92 * (1.0 - u) ** 0.85


def unit(v):
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(norm, 1e-8)


def fib_sphere(n):
    i = np.arange(n, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * i / n)
    theta = np.pi * (1.0 + 5.0 ** 0.5) * i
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

    def add(self, pos, nrm, col, kind, t0, base=1.0, centre=None, phase=0.0, pop=False):
        pos = np.asarray(pos, dtype=np.float64)
        n = len(pos)
        nrm = np.broadcast_to(np.asarray(nrm, dtype=np.float64), (n, 3)).copy()
        col = np.broadcast_to(np.asarray(col, dtype=np.float64), (n, 3)).copy()
        kind_arr = np.full(n, kind, dtype=np.int32)
        t0_arr = np.broadcast_to(np.asarray(t0, dtype=np.float64), (n,)).copy()
        base_arr = np.broadcast_to(np.asarray(base, dtype=np.float64), (n,)).copy()
        if centre is None:
            centre_arr = pos.copy()
        else:
            centre_arr = np.broadcast_to(np.asarray(centre, dtype=np.float64), (n, 3)).copy()
        phase_arr = np.broadcast_to(np.asarray(phase, dtype=np.float64), (n,)).copy()
        pop_arr = np.full(n, pop, dtype=bool)

        self.pos.append(pos)
        self.nrm.append(nrm)
        self.col.append(col)
        self.kind.append(kind_arr)
        self.t0.append(t0_arr)
        self.base.append(base_arr)
        self.centre.append(centre_arr)
        self.phase.append(phase_arr)
        self.pop.append(pop_arr)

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
        }


def grow_time(y):
    return T_GROW[0] + (T_GROW[1] - T_GROW[0]) * np.clip((y - GROUND) / (Y1 - GROUND), 0.0, 1.0)


def build():
    rng = np.random.default_rng(7)
    q = Parts()
    tips = []

    # needles: whorls of drooping branches, denser and longer at the bottom
    for i, y in enumerate(np.linspace(Y0 + 0.02, Y1 - 0.06, 24)):
        u = (y - Y0) / (Y1 - Y0)
        R = envelope(y) + 0.05
        nb = int(6 + 12 * (1 - u))
        for b in range(nb):
            a = TAU * (b + 0.5 * rng.random()) / nb + i * 0.77
            L = R * rng.uniform(0.85, 1.08)
            n = int(25 + 270 * L)
            s = rng.random(n) ** 0.65
            d = np.array([np.cos(a), 0, np.sin(a)])
            side = np.array([-np.sin(a), 0, np.cos(a)])
            spread = (0.025 + 0.09 * s) * rng.normal(0, 1, n)
            sl = s * L
            p = d * sl[:, None] + side * spread[:, None]
            p[:, 1] = y + 0.06 * sl - 0.20 * sl ** 2 + 0.012 * rng.normal(0, 1, n)
            nrm = unit(d * 0.75 + np.array([0, 0.55, 0]) + 0.3 * rng.normal(0, 1, (n, 3)))
            ao = (0.30 + 0.70 * s ** 1.3) * rng.uniform(0.75, 1.1, n)
            snow = (s > 0.5) & (rng.random(n) < 0.06 * s) & (nrm[:, 1] > 0.5)
            green = np.array([0.10, 0.48, 0.18]) + np.array([0.12, 0.38, 0.14]) * rng.random((n, 1))
            q.add(p, nrm, np.where(snow[:, None], WHITE, green), np.where(snow, SNOW, NEEDLE),
                  grow_time(y) + 0.45 * s, base=np.where(snow, 1.0, ao))
            tl = 0.93 * L
            tips.append(d * tl + [0, y + 0.06 * tl - 0.20 * tl ** 2, 0])

    # dark inner cone
    m = 6000
    y = Y0 + (Y1 - 0.1 - Y0) * rng.random(m)
    phi = rng.random(m) * TAU
    out = np.stack([np.cos(phi), np.full(m, 0.3), np.sin(phi)], 1)
    r = 0.6 * envelope(y)
    q.add(np.stack([np.cos(phi) * r, y, np.sin(phi) * r], 1), out, (0.10, 0.42, 0.16), NEEDLE, grow_time(y),
          base=0.75)

    # trunk
    m = 1500
    y, phi = GROUND + rng.random(m) * (Y0 + 0.1 - GROUND), rng.random(m) * TAU
    n = np.stack([np.cos(phi), np.zeros(m), np.sin(phi)], 1)
    bark = 0.75 + 0.25 * np.sign(np.sin(phi * 30 + y * 5))
    q.add(n * 0.08 + np.stack([np.zeros(m), y, np.zeros(m)], 1), n, np.array([0.42, 0.26, 0.14]) * bark[:, None],
          TRUNK, grow_time(y))

    # tinsel garland
    u = np.linspace(0, 1, 2600)
    turns = 3.6
    yg = Y0 + 0.15 + (Y1 - Y0 - 0.45) * u
    ag = TAU * turns * u + 0.9
    swag = -0.07 * np.abs(np.sin(ag * 2.5))
    rg = envelope(yg) + 0.07
    line = np.stack([np.cos(ag) * rg, yg + swag, np.sin(ag) * rg], 1)
    for _ in range(4):
        nrm = np.stack([np.cos(ag), np.full_like(u, 0.3), np.sin(ag)], 1) + 0.6 * rng.normal(0, 1, (len(u), 3))
        q.add(line + 0.016 * rng.normal(0, 1, line.shape), nrm, GOLD, TINSEL,
              T_GARLAND[0] + u * (T_GARLAND[1] - T_GARLAND[0]), phase=rng.random(len(u)) * TAU)

    # baubles
    sphere = fib_sphere(160)
    for k in range(34):
        u = (k + rng.random()) / 34
        y = Y0 + 0.08 + u * (Y1 - Y0 - 0.38)
        a = k * 2.39996 + rng.random() * 0.4
        c = np.array([np.cos(a), 0, np.sin(a)]) * envelope(y) + [0, y - 0.03, 0]
        rad = 0.058 + 0.032 * (1 - u)
        col = RED if k % 2 == 0 else BAUBLE_GOLD
        if k % 6 == 5:
            col = SILVER
        q.add(c + sphere * rad, sphere, col, BALL, T_BALLS[0] + rng.random() * (T_BALLS[1] - T_BALLS[0]),
              centre=c, pop=True)

    # fairy lights
    tips = np.array(tips)
    pick = rng.choice(len(tips), min(170, len(tips)), replace=False)
    bulb = fib_sphere(16)
    light_t0 = T_LIGHTS[0] + rng.random(len(pick)) * (T_LIGHTS[1] - T_LIGHTS[0])
    for c, t0 in zip(tips[pick], light_t0):
        col = WARM if rng.random() < 0.8 else (1.0, 0.95, 0.85)
        q.add(c + bulb * 0.03, bulb, col, LIGHT, t0, centre=c, phase=rng.random() * TAU)

    # presents
    gifts = [
        (0.3, 1.12, 0.30, 0.24, 0.28, 0.4, RED, GOLD),
        (1.5, 1.18, 0.26, 0.30, 0.26, 0.8, BLUE, GOLD),
        (2.6, 1.10, 0.34, 0.18, 0.26, 1.0, GOLD, RED),
        (3.7, 1.18, 0.24, 0.26, 0.24, 0.2, RED, GOLD),
        (4.7, 1.12, 0.30, 0.22, 0.30, 0.1, GREEN_BOX, RED),
        (5.6, 1.22, 0.22, 0.24, 0.22, 0.6, BLUE, SILVER),
    ]
    loop = fib_sphere(80)
    for g, (a, dist, w, h, d, rot, body, rib) in enumerate(gifts):
        areas = np.array([w * d, h * d, h * d, h * w, h * w])
        m = int(5000 * areas.sum())
        face = rng.choice(5, m, p=areas / areas.sum())
        fa, fb = rng.random(m) - 0.5, rng.random(m) - 0.5
        lx = np.select([face == 0, face == 1, face == 2], [fa * w, np.full(m, w / 2), np.full(m, -w / 2)], fa * w)
        ly = np.where(face == 0, h, (fb + 0.5) * h)
        lz = np.select([face == 0, face <= 2, face == 3], [fb * d, fa * d, np.full(m, d / 2)], np.full(m, -d / 2))
        n = np.array([[0, 1, 0], [1, 0, 0], [-1, 0, 0], [0, 0, 1], [0, 0, -1.0]])[face]
        on_x, on_z = np.abs(lx) < 0.022, np.abs(lz) < 0.022
        ribbon = np.select([face == 0, face <= 2], [on_x | on_z, on_z], on_x)
        bow = np.concatenate([loop * [0.05, 0.03, 0.025] + [sx * 0.045, h + 0.025, 0] for sx in (-1, 1)])
        bow_n = unit(np.concatenate([loop, loop]))
        pts_local = np.concatenate([np.stack([lx, ly, lz], 1), bow], 0)
        nrm_local = np.concatenate([n, bow_n], 0)
        is_rib = np.concatenate([ribbon, np.ones(len(bow), dtype=bool)])

        cr, sr = math.cos(rot), math.sin(rot)
        rot_m = np.array([[cr, 0.0, sr], [0.0, 1.0, 0.0], [-sr, 0.0, cr]])
        centre = np.array([math.cos(a) * dist, GROUND, math.sin(a) * dist])
        pts_world = pts_local @ rot_m.T + centre
        nrm_world = nrm_local @ rot_m.T
        cols = np.where(is_rib[:, None], rib, body)
        q.add(pts_world, nrm_world, cols, GIFT, T_GROW[0] + 0.4 + g * 0.25, centre=centre, pop=True)

    return q.pack(), len(pick)


def build_bg():
    rng = np.random.default_rng(42)
    n_snow = 220
    x = rng.random(n_snow)
    y = rng.random(n_snow)
    speed = rng.uniform(0.03, 0.10, n_snow)
    phase = rng.uniform(0, TAU, n_snow)
    glyph = rng.choice([ord("."), ord("."), ord("-"), ord("+"), ord("*")], n_snow, p=[0.45, 0.25, 0.15, 0.10, 0.05])
    bright = rng.uniform(0.20, 0.55, n_snow)
    return x, y, speed, phase, glyph, bright


def project(pts, cols, rows, aspect, yaw=0.0):
    cy, sy = math.cos(yaw), math.sin(yaw)
    x = pts[:, 0] * cy - pts[:, 2] * sy
    z = pts[:, 0] * sy + pts[:, 2] * cy
    y = pts[:, 1]

    pitch = 0.14
    cp, sp = math.cos(pitch), math.sin(pitch)
    yr = y * cp - z * sp
    zr = y * sp + z * cp

    cam_dist = 3.55
    depth = cam_dist + zr
    scale = min(rows * 1.55, cols * aspect * 1.15) / np.maximum(depth, 0.4)
    sx = cols * 0.5 + x * scale / aspect
    sy_scr = rows * 0.52 - yr * scale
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


def star(char, col, cx, cy, size, t, power, cell, flash=0.0):
    tint = np.array(GOLD) + (1 - np.array(GOLD)) * flash
    power = power * (1 + 1.6 * flash)
    for k in range(8):
        ang = k * TAU / 8 + 0.10 * np.sin(t * 0.7)
        if np.sin(ang) < -0.3:
            continue
        reach = size * (3.0 + 0.8 * np.sin(t * 3 + k * 1.3)) * (1.0 if k % 2 == 0 else 0.7)
        ch = "-|/\\"[int(round((np.degrees(ang) % 180) / 45)) % 4]
        for s in np.arange(size * 1.1, reach, 0.5):
            y, x = int(round(cy - np.sin(ang) * s)), int(round(cx + np.cos(ang) * s / cell))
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


def frame(scene, bg, n_lights, t, cols, rows, aspect):
    char = np.zeros((rows, cols), dtype=np.int32)
    col = np.zeros((rows, cols, 3), dtype=np.float64)

    # Падающий снег
    bx, by, bspeed, bphase, bglyph, bbright = bg
    y_now = ((by + t * bspeed) % 1.0) * rows
    x_now = ((bx + 0.015 * np.sin(t * 0.9 + bphase)) % 1.0) * cols
    ix = np.clip(x_now.astype(np.int32), 0, cols - 1)
    iy = np.clip(y_now.astype(np.int32), 0, rows - 1)
    char[iy, ix] = bglyph
    col[iy, ix] = np.array([0.75, 0.82, 0.95]) * bbright[:, None]

    # Активные 3D-точки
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

    age = t - t0_v
    if np.any(pop):
        s_pop = np.clip(age[pop] / 0.35, 0.0, 1.0)
        scale_pop = 1.0 - (1.0 - s_pop) ** 3
        pts[pop] = centre[pop] + (pts[pop] - centre[pop]) * scale_pop[:, None]

    yaw = t * 0.32
    cy, sy = math.cos(yaw), math.sin(yaw)
    nrm_rot = np.stack([
        nrm[:, 0] * cy - nrm[:, 2] * sy,
        nrm[:, 1],
        nrm[:, 0] * sy + nrm[:, 2] * cy,
    ], axis=1)

    sx, sy_scr, depth = project(pts, cols, rows, aspect, yaw=yaw)
    ix = np.round(sx).astype(np.int32)
    iy = np.round(sy_scr).astype(np.int32)
    in_bounds = (ix >= 0) & (ix < cols) & (iy >= 0) & (iy < rows)

    ix = ix[in_bounds]
    iy = iy[in_bounds]
    depth = depth[in_bounds]
    nrm_rot = nrm_rot[in_bounds]
    base_col = base_col[in_bounds]
    kind = kind[in_bounds]
    base_ao = base_ao[in_bounds]
    phase = phase[in_bounds]

    light_dir = np.array([0.45, 0.65, -0.60])
    light_dir /= np.linalg.norm(light_dir)
    diff = np.clip((nrm_rot * light_dir).sum(axis=1), 0.0, 1.0)
    lum = (0.28 + 0.72 * diff) * base_ao

    lum = np.where(kind == TINSEL, lum + 0.45 * np.maximum(0.0, np.sin(t * 5.0 + phase)), lum)
    spec = np.clip(nrm_rot[:, 2] * -0.7 + nrm_rot[:, 1] * 0.7, 0.0, 1.0) ** 6
    lum = np.where(kind == BALL, lum + 0.65 * spec, lum)
    twinkle = 0.65 + 0.55 * np.sin(t * 4.5 + phase)
    lum = np.where(kind == LIGHT, 1.15 * twinkle, lum)

    lum = np.clip(lum, 0.08, 1.25)
    ramp_idx = np.clip((lum * (len(RAMP) - 1)).astype(np.int32), 1, len(RAMP) - 1)
    glyphs = RAMP_CODES[ramp_idx]
    final_col = np.clip(base_col * lum[:, None], 0.0, 1.0)

    order = np.argsort(-depth)
    char[iy[order], ix[order]] = glyphs[order]
    col[iy[order], ix[order]] = final_col[order]

    on = float(t >= T_STAR)
    flash = float(np.clip(1.0 - (t - T_STAR) / 1.0, 0.0, 1.0) ** 2) if on else 0.0
    tx, ty, _ = project(np.array([[0.0, Y1 + 0.09, 0.0]]), cols, rows, aspect, yaw=yaw)
    star_size = max(1.3, min(rows, cols * aspect) * 0.055) * (0.55 + 0.45 * on) * (1 + 0.05 * np.sin(t * 4))
    star(char, col, int(tx[0]), int(ty[0]), star_size, t, 1.0, aspect, flash=flash)

    if t > T_MSG and cols >= len(MESSAGE) + 2:
        row = max(2, rows - 3)
        x0 = (cols - len(MESSAGE)) // 2
        shown = min(len(MESSAGE), int((t - T_MSG) * 10))
        char[row - 1:min(rows, row + 2), max(x0 - 3, 0):min(cols, x0 + shown + 3)] = 0
        for i, ch in enumerate(MESSAGE[:shown]):
            if ch != " ":
                tint = (RED, GOLD, GREEN_BOX)[(i // 2 + int(t * 1.5)) % 3]
                put(char, col, row, x0 + i, ch, tint, 0.85 + 0.25 * np.sin(t * 5 + i))

    lights_on = int(n_lights * np.clip((t - T_LIGHTS[0]) / (T_LIGHTS[1] - T_LIGHTS[0]), 0.0, 1.0))
    info = {
        "rotation": math.degrees(yaw) % 360.0,
        "lights": lights_on,
        "letters": int((char > 0).sum()),
    }
    return char, col, info


def render_ansi(char, col, t, info):
    rgb = (np.clip(col, 0.0, 1.0) * 255).astype(np.uint8)
    rows, cols = char.shape
    lines = ["\x1b[H"]
    for y in range(rows):
        row_chars = char[y]
        row_rgb = rgb[y]
        out = []
        last_rgb = None
        for x in range(cols):
            c = int(row_chars[x])
            if c < 32:
                out.append(" ")
            else:
                cur_rgb = (int(row_rgb[x, 0]), int(row_rgb[x, 1]), int(row_rgb[x, 2]))
                if cur_rgb != last_rgb:
                    out.append(f"\x1b[38;2;{cur_rgb[0]};{cur_rgb[1]};{cur_rgb[2]}m")
                    last_rgb = cur_rgb
                out.append(chr(c))
        lines.append("".join(out) + "\x1b[0m")

    hud1 = f"\x1b[38;2;176;168;196m{AUTHOR}\x1b[0m  \x1b[38;2;255;196;90mt {t:05.2f}s\x1b[0m"
    hud2 = (
        f"\x1b[38;2;96;104;122m"
        f"rot {info['rotation']:06.2f}°  lights {info['lights']}  letters {info['letters']:,}  [Ctrl+C exit]"
        f"\x1b[0m"
    )
    lines.append(hud1[:cols + 60])
    lines.append(hud2[:cols + 60])
    return "\n".join(lines)


def main():
    scene, n_lights = build()
    bg = build_bg()
    aspect = 0.5  # Соотношение ширины к высоте символа в терминале

    sys.stdout.write("\x1b[?25l\x1b[2J")
    sys.stdout.flush()
    t0_wall = time.perf_counter()
    fps = 24.0
    frame_dt = 1.0 / fps

    try:
        while True:
            loop_start = time.perf_counter()
            t = loop_start - t0_wall
            term = shutil.get_terminal_size((80, 36))
            cols = max(30, term.columns)
            rows = max(16, term.lines - 3)

            char, col, info = frame(scene, bg, n_lights, t, cols, rows, aspect)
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
