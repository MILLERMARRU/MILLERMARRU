"""Genera los GIF del paisaje de la tarjeta: el columpio del sauce junto al lago.

Un sauce llorón a la orilla de un lago, con un columpio de cuerda colgado de su
rama, que pasa por verano, otoño, invierno y primavera (con flores en el pasto)
y vuelve al verano en un bucle de 21 s sin costura. Una niña entra por la esquina inferior izquierda, camina
hasta el columpio, se sube y se queda columpiándose. Estilo inspirado en las
animaciones de pixel art de @dwcminh.ascii; la escena y el código están
escritos desde cero.

Son tres capas que build_card.py apila y que el navegador arranca a la vez:
  assets/lakeside.gif             el paisaje, en bucle (columpio vacío)
  assets/lakeside_girl.gif        la niña columpiándose, en bucle (fondo transparente)
  assets/lakeside_girl_intro.gif  una sola vez: la niña llega y se sube; mientras
                                  tanto tapa a la de la capa anterior con el
                                  paisaje, y al terminar queda transparente.

La escena se calcula en una cuadrícula de COLS x ROWS celdas y cada celda es un
punto de la pantalla LED que build_card.py dibuja encima con una máscara
vectorial. Por eso el GIF pesa tan poco: la textura de puntos la pone el SVG,
no los píxeles.

Solo se corre en local cuando cambia la escena (necesita numpy, Pillow y
ffmpeg); el workflow diario se limita a incrustar los GIF ya hechos.

Uso:
    python tools/build_lakeside.py                 # escribe los tres GIF
    python tools/build_lakeside.py --sheet hoja.png --no-gif   # solo una hoja de contactos
"""

from __future__ import annotations

import argparse
import math
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "assets" / "lakeside.gif"
OUT_GIRL = ROOT / "assets" / "lakeside_girl.gif"
OUT_INTRO = ROOT / "assets" / "lakeside_girl_intro.gif"

# ══ Lienzo y tiempo ─────────────────────────────────────────────────────────
COLS, ROWS = 170, 105     # celdas = puntos de la pantalla (formato ancho)
SS = 3                    # sobremuestreo: cada celda se calcula con 3x3 muestras
FPS = 20
LOOP = 21.0               # todo lo periódico divide 21 s, así el bucle no salta
FRAMES = int(LOOP * FPS)
TAU = 2 * math.pi

rng = np.random.default_rng(7)
LAT = rng.random((256, 256))

# Coordenadas en unidades de celda (centro de cada muestra).
X, Y = np.meshgrid((np.arange(COLS * SS) + 0.5) / SS, (np.arange(ROWS * SS) + 0.5) / SS)


# ══ Utilidades ──────────────────────────────────────────────────────────────
def smooth(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def mix(a, b, t):
    t = np.asarray(t, dtype=np.float64)
    if t.ndim:
        t = t[..., None]
    return a + (b - a) * t


def vnoise(x, y):
    """Ruido de valor suave sobre una red aleatoria de 256x256 que se repite."""
    xi, yi = np.floor(x), np.floor(y)
    fx, fy = x - xi, y - yi
    fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
    x0 = np.asarray(xi).astype(np.int64) & 255
    y0 = np.asarray(yi).astype(np.int64) & 255
    x1, y1 = (x0 + 1) & 255, (y0 + 1) & 255
    a, b, c, d = LAT[y0, x0], LAT[y0, x1], LAT[y1, x0], LAT[y1, x1]
    return a + (b - a) * fx + (c - a) * fy + (a - b - c + d) * fx * fy


def fbm(x, y, octaves=4):
    total, amp, norm = 0.0, 0.5, 0.0
    for i in range(octaves):
        total = total + amp * vnoise(x + 19.1 * i, y + 47.3 * i)
        norm += amp
        amp *= 0.5
        x, y = x * 2, y * 2
    return total / norm


def segment_dist(px, py, ax, ay, bx, by):
    """Distancia de cada punto al segmento AB y posición (0..1) a lo largo de él."""
    dx, dy = bx - ax, by - ay
    h = np.clip(((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy + 1e-9), 0, 1)
    return np.hypot(px - ax - h * dx, py - ay - h * dy), h


def box(x_lo, x_hi, y_lo, y_hi):
    """Recorte de la rejilla sobremuestreada que cubre un rectángulo en celdas."""
    xl, xh = max(int(x_lo * SS), 0), min(int(math.ceil(x_hi * SS)), COLS * SS)
    yl, yh = max(int(y_lo * SS), 0), min(int(math.ceil(y_hi * SS)), ROWS * SS)
    if xl >= xh or yl >= yh:
        return None
    return np.s_[yl:yh, xl:xh]


def stroke(mask, pts, hw0, hw1):
    """Pinta en `mask` una línea gruesa que se afina de hw0 a hw1 (en celdas)."""
    n = len(pts) - 1
    for i in range(n):
        (ax, ay), (bx, by) = pts[i], pts[i + 1]
        w0 = hw0 + (hw1 - hw0) * i / n
        w1 = hw0 + (hw1 - hw0) * (i + 1) / n
        pad = max(w0, w1) + 1
        sl = box(min(ax, bx) - pad, max(ax, bx) + pad, min(ay, by) - pad, max(ay, by) + pad)
        if sl is None:
            continue
        d, h = segment_dist(X[sl], Y[sl], ax, ay, bx, by)
        cov = np.clip((w0 + (w1 - w0) * h - d) * SS + 0.5, 0, 1)
        np.maximum(mask[sl], cov, out=mask[sl])


def bezier(p0, p1, p2, n=48):
    s = np.linspace(0, 1, n)[:, None]
    p0, p1, p2 = (np.asarray(p, dtype=np.float64) for p in (p0, p1, p2))
    return (1 - s) ** 2 * p0 + 2 * (1 - s) * s * p1 + s ** 2 * p2


def C(r, g, b):
    return np.array([r, g, b], dtype=np.float64)


# ══ Paletas ─────────────────────────────────────────────────────────────────
# Paisaje: (verano, otoño, invierno).
ENV = {
    "sky_glow":    (C(.90, 1.0, .90), C(1.0, .93, .70), C(.90, .94, 1.0)),
    "sky_top":     (C(.40, .58, .52), C(.58, .50, .34), C(.56, .64, .78)),
    "sky_low":     (C(.64, .80, .74), C(.80, .72, .54), C(.78, .85, .95)),
    "hill":        (C(.44, .62, .56), C(.62, .56, .38), C(.60, .68, .82)),
    "shore":       (C(.04, .17, .08), C(.18, .18, .05), C(.20, .27, .40)),
    "shore_lit":   (C(.20, .40, .16), C(.44, .38, .10), C(.38, .47, .62)),
    "lake_far":    (C(.40, .80, .80), C(.46, .76, .72), C(.62, .70, .80)),
    "lake_near":   (C(.02, .36, .50), C(.03, .36, .46), C(.28, .36, .50)),
    "grass":       (C(.30, .53, .05), C(.76, .60, .11), C(.46, .44, .32)),
    "grass_lit":   (C(.52, .75, .17), C(.90, .76, .28), C(.60, .58, .44)),
    "grass_shade": (C(.03, .14, .02), C(.18, .13, .03), C(.26, .26, .22)),
    "ray":         (C(1.0, 1.0, .82), C(1.0, .86, .55), C(.92, .95, 1.0)),
}
# Copa y lloronas: (verano, otoño). "hot" es el brillo de las hojas al sol.
LEAF = {
    "dark":      (C(.02, .11, .02), C(.20, .03, .01)),
    "mid":       (C(.24, .52, .03), C(.86, .30, .02)),
    "lit":       (C(.58, .82, .12), C(.96, .56, .08)),
    "hot":       (C(.88, .96, .46), C(1.0, .82, .42)),
    "frond":     (C(.42, .70, .04), C(.96, .44, .04)),
    "frond_lit": (C(.76, .92, .28), C(1.0, .74, .26)),
}
SNOW, SNOW_SHADE = C(.94, .97, 1.0), C(.60, .70, .90)
BARK, BARK_LIT = C(.17, .10, .06), C(.56, .36, .20)
BRANCH, TWIG = C(.13, .08, .05), C(.36, .25, .13)
ROPE = C(.93, .83, .64)
WOOD, WOOD_LIT = C(.62, .45, .28), C(.95, .78, .52)
FALL_COLS = np.stack([C(.96, .46, .08), C(.86, .22, .05), C(1.0, .72, .22), C(.72, .32, .08)])
SUMMER_LEAF = C(.62, .82, .18)
FISH = C(.97, .80, .62)
BUTTERFLY = C(1.0, .96, .70)
SPARK = C(1.0, 1.0, .93)


# Primavera: el pasto y las hojas nuevas, de un verde más tierno.
ENV_SPRING = {"grass": C(.34, .58, .10), "grass_lit": C(.56, .78, .24), "grass_shade": C(.05, .17, .04)}
LEAF_SPRING = {
    "dark": C(.06, .20, .04), "mid": C(.36, .64, .12), "lit": C(.66, .86, .28),
    "hot": C(.90, .98, .58), "frond": C(.50, .76, .16), "frond_lit": C(.80, .94, .40),
}
FLOWER_COLS = np.stack([C(1.0, 1.0, .94), C(1.0, .55, .78), C(1.0, .86, .22), C(.74, .60, 1.0), C(1.0, .42, .38)])
FLOWER_EYE, FLOWER_EYE_GOLD = C(1.0, .84, .20), C(.95, .55, .10)
BLOSSOM_COLS = np.stack([C(1.0, .78, .88), C(1.0, .95, .97)])
PETAL = C(1.0, .76, .86)


def env(key, sn):
    s, a, w = ENV[key]
    base = s + (a - s) * (sn.aut * (1 - sn.win))
    if key in ENV_SPRING:
        base = base + (ENV_SPRING[key] - base) * (sn.spr * (1 - sn.win))
    return base + (w - base) * sn.win


def leafcol(key, aut, spr=0.0):
    s, a = LEAF[key]
    col = s + (a - s) * aut
    return col + (LEAF_SPRING[key] - col) * spr


def ramp(v, stops, cols):
    """Degradado por tramos: v (0..1) recorre los colores cols en las paradas stops."""
    out = np.broadcast_to(cols[0], v.shape + (3,)).copy()
    for (s0, s1), (c0, c1) in zip(zip(stops, stops[1:]), zip(cols, cols[1:])):
        k = np.clip((v - s0) / (s1 - s0), 0, 1)[..., None]
        out = np.where((v >= s0)[..., None], c0 + (c1 - c0) * k, out)
    return out


# ══ Estaciones ──────────────────────────────────────────────────────────────
def seasons(t):
    """Cuánto de cada estación hay en el instante t (0..LOOP)."""
    # Verano 0-4.5 s, otoño hasta 10, invierno hasta 15.5 y primavera hasta 21,
    # que empalma otra vez con el verano.
    aut = smooth(4.2, 5.8, t) * (1 - smooth(11.6, 12.6, t))     # hojas teñidas de otoño
    win = smooth(9.6, 11.6, t) * (1 - smooth(15.2, 16.8, t))    # el paisaje se enfría
    leaf = 1 - smooth(8.6, 10.8, t) + smooth(15.6, 18.2, t)     # cuánta hoja queda
    snow = smooth(10.4, 12.6, t) * (1 - smooth(15.0, 16.4, t))  # nieve en el suelo
    fall = smooth(10.0, 11.2, t) * (1 - smooth(14.0, 15.2, t))  # nevada
    litter = smooth(5.8, 9.5, t) * (1 - smooth(11.2, 12.8, t))  # hojas en el pasto
    spr = smooth(15.0, 16.6, t) * (1 - smooth(19.4, 20.9, t))   # brotes tiernos
    bloom = smooth(15.8, 18.4, t) + 1 - smooth(4.4, 6.6, t)     # flores: primavera y verano
    sun = (1 - 0.3 * aut) * (1 - 0.92 * win)
    return SimpleNamespace(aut=aut, win=win, leaf=leaf, snow=snow, fall=fall,
                           litter=litter, spr=spr, bloom=bloom, sun=sun)


def wind(t):
    """La brisa, en celdas de vaivén."""
    return (0.9 * math.sin(TAU * t / 7) + 0.5 * math.sin(TAU * t / 3.5 + 1.3)
            + 0.25 * math.sin(TAU * t / 1.5 + 0.4))


# ══ Escena fija ─────────────────────────────────────────────────────────────
WATER = 46.0       # línea donde el lago toca la orilla lejana
SEAT_Y = 76.0      # altura del asiento en reposo
SHADOW_Y = 84.0    # sombra del columpio en el pasto
TRUNK_BASE = 83.0  # donde el tronco entra en la tierra


def grass_edge(x):
    return 70 + 2.0 * np.sin(x * 0.05 + 0.5) + 4.0 * (fbm(x * 0.12, 2.2, 3) - 0.5)


def shore_top(x):
    return 40.5 - 4 * fbm(x * 0.08, 3.3, 3) - 1.4 * np.abs(np.sin(x * 0.45 + 3 * fbm(x * 0.04, 8.8, 2)))


def trunk_edges(y):
    flare = smooth(66, TRUNK_BASE, y) ** 2
    left = 133 + 2.0 * np.sin(y * 0.06 + 0.6) - 7 * flare
    right = 146 + 1.5 * np.sin(y * 0.07 + 2.0) + 6 * flare
    return left, right


GEDGE = grass_edge(X)
LAKE = (Y >= WATER) & (Y < GEDGE)
GRASS = Y >= GEDGE
SHORE_TOP = shore_top(X)
SHORE = (Y >= SHORE_TOP) & (Y < WATER)
HILL = (Y >= 35 - 3.5 * fbm(X * 0.04, 5.5, 3)) & (Y < WATER) & ~SHORE
SHORE_TEX = fbm(X * 0.35, Y * 0.35, 3)
LAKE_N = fbm(X * 0.08, Y * 0.3, 3)
GRASS_TEX = vnoise(X * 1.7, Y * 0.30)
SNOW_N = fbm(X * 0.07, Y * 0.10 + 7.7, 4)
SNOW_T = vnoise(X * 0.5, Y * 0.5)
HASH_A = rng.random(X.shape)
HASH_B = rng.random(X.shape)
# Azar por celda (no por muestra): da el moteado punto a punto de la pantalla.
_cell_rng = np.random.default_rng(11)
CELL_A = np.kron(_cell_rng.random((ROWS, COLS)), np.ones((SS, SS)))
CELL_B = np.kron(_cell_rng.random((ROWS, COLS)), np.ones((SS, SS)))

# ══ Detalle fino ─────────────────────────────────────────────────────────────
# Texturas de alta frecuencia que dan el detalle punto a punto: briznas de
# pasto, motas de sol en la sombra, racimos y hojitas de la copa, vetas del
# agua y corteza. Usan su propio generador para no mover nada de lo de arriba.
_detail_rng = np.random.default_rng(13)
GRASS_BLADE = vnoise(X * 2.6 + 11, Y * 0.55)       # briznas: vetas verticales
GRASS_FLECK = vnoise(X * 0.45 + 31, Y * 0.8)       # motas de sol entre la sombra
LEAF_TEX = vnoise(X * 0.8 + 57, Y * 0.9)           # racimos de hojas
LEAF_FINE = vnoise(X * 2.1 + 3, Y * 2.1)           # hojitas sueltas
LAKE_STREAK = vnoise(X * 0.21 + 70, Y * 1.9)       # vetas horizontales del agua
BRANCH_TEX = vnoise(X * 1.3 + 21, Y * 1.3)         # nudos y grietas de la corteza
DOT_JIT = _detail_rng.random((ROWS, COLS))         # brillo propio de cada punto
CANOPY_SPK = _detail_rng.random((ROWS, COLS))      # qué puntos de la copa destellan
CANOPY_PH = _detail_rng.random((ROWS, COLS))

# Hojas caídas: una por celda, para que cada una sea un punto entero.
LIT_H = np.kron(rng.random((ROWS, COLS)), np.ones((SS, SS)))
LIT_C = FALL_COLS[np.kron(rng.integers(0, 4, (ROWS, COLS)), np.ones((SS, SS), dtype=int))]

# El tronco, con luz por la izquierda y sombra a la derecha.
_left, _right = trunk_edges(Y)
_bottom = TRUNK_BASE + 2.0 * fbm(X * 0.3, 5.5, 2)
TRUNK = (np.clip((X - _left) * SS + 0.5, 0, 1) * np.clip((_right - X) * SS + 0.5, 0, 1)
         * np.clip((_bottom - Y) * SS + 0.5, 0, 1))
_u = np.clip((X - _left) / (_right - _left), 0, 1)
_bark = (0.50 + 0.50 * vnoise(X * 1.1, Y * 0.05) + 0.45 * (vnoise(X * 2.3 + 40, Y * 0.12) - 0.5)
         + 0.30 * (BRANCH_TEX - 0.5))
# Grietas oscuras que corren a lo largo del tronco.
_crack = smooth(0.62, 0.80, vnoise(X * 1.6 + 90, Y * 0.09)) * 0.65
TRUNK_COL = BARK * (_bark * (1 - _crack) * (1 - 0.50 * smooth(0.45, 1.0, _u)))[..., None]
TRUNK_RIM = (1 - smooth(0.0, 0.30, _u)) * (0.40 + 0.60 * vnoise(X * 0.6, Y * 0.12)) * (1 - _crack)

# Raíces: se abren desde el pie del tronco y se hunden en el pasto.
ROOTS = np.zeros(X.shape)
for _p0, _p1, _p2, _hw in (((128.0, 79.5), (121.5, 83.6), (113.5, 85.4), 2.0),
                           ((132.0, 82.0), (128.0, 85.2), (123.0, 86.8), 1.5),
                           ((150.0, 79.5), (156.0, 83.4), (163.0, 85.0), 1.8),
                           ((139.0, 82.5), (138.2, 85.4), (136.5, 87.4), 1.4),
                           ((145.5, 82.5), (147.5, 85.3), (150.5, 86.9), 1.2)):
    stroke(ROOTS, bezier(_p0, _p1, _p2, 24), _hw, _hw * 0.3)
ROOTS *= 1 - TRUNK                                          # solo lo que asoma
ROOT_TOP = np.clip(ROOTS - np.roll(ROOTS, SS, axis=0), 0, 1)  # el lomo, donde pega la luz
# Briznas delante del pie del tronco: el pasto tapa la base y las raíces.
_blade_h = 3.4 * vnoise(X * 2.4 + 5, 3.3) ** 1.6 + 0.8 * vnoise(X * 0.6 + 9, 1.1)
TUFT = (np.clip((Y - (85.8 - _blade_h)) * SS + 0.5, 0, 1)
        * smooth(108, 116, X) * (1 - smooth(162, 170, X)) * (Y > 76))
# Sombra de contacto: el pasto se oscurece alrededor del pie del árbol.
TRUNK_AO = np.exp(-(((X - 139) / 22) ** 2 + ((Y - 85.5) / 2.6) ** 2))

# ══ Flores ───────────────────────────────────────────────────────────────────
# Matas de flores en el pasto: cada flor es un punto (o una crucecita de cinco
# cerca de la cámara). Abren de a poco en primavera, siguen en verano y se van
# en otoño; FL_T dice en qué punto de sn.bloom abre cada una.
FL_T = np.full((ROWS, COLS), np.inf)
FL_C = np.zeros((ROWS, COLS, 3))
_fr, _fc = np.mgrid[0:ROWS, 0:COLS]
_gedge_c = grass_edge(_fc + 0.5)
_patch = vnoise(_fc * 0.16 + 140, _fr * 0.30 + 40)
_dens = (0.015 + 0.16 * smooth(0.50, 0.75, _patch)) * smooth(_gedge_c + 1.5, _gedge_c + 6, _fr + 0.5)
_free = ~((_fc > 108) & (_fc < 166) & (_fr < 89))     # ni el tronco ni las raíces
for _r, _c in zip(*np.where((_detail_rng.random((ROWS, COLS)) < _dens) & _free)):
    _t0 = _detail_rng.uniform(0.02, 0.97)
    _k = int(_detail_rng.integers(0, len(FLOWER_COLS)))
    if _r > 91 and _detail_rng.random() < 0.35 and 0 < _c < COLS - 1 and _r < ROWS - 1:
        for _dr, _dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            if FL_T[_r + _dr, _c + _dc] == np.inf:
                FL_T[_r + _dr, _c + _dc], FL_C[_r + _dr, _c + _dc] = _t0 + 0.01, FLOWER_COLS[_k]
        FL_T[_r, _c], FL_C[_r, _c] = _t0, (FLOWER_EYE_GOLD if _k == 2 else FLOWER_EYE)
    elif FL_T[_r, _c] == np.inf:
        FL_T[_r, _c], FL_C[_r, _c] = _t0, FLOWER_COLS[_k]
FL_T = np.kron(FL_T, np.ones((SS, SS)))
FL_C = np.kron(FL_C, np.ones((SS, SS, 1)))

# Brotes en flor en la copa durante la primavera, y pétalos que caen.
BLOSSOM_H = _detail_rng.random((ROWS, COLS))
BLOSSOM_K = _detail_rng.integers(0, len(BLOSSOM_COLS), (ROWS, COLS))
N_PETALS = 36
PETALS = dict(
    t0=_detail_rng.uniform(15.8, 17.6, N_PETALS), dur=_detail_rng.uniform(2.2, 2.8, N_PETALS),
    x0=_detail_rng.uniform(4, 126, N_PETALS), y0=_detail_rng.uniform(6, 24, N_PETALS),
    land=_detail_rng.uniform(50, 103, N_PETALS), amp=_detail_rng.uniform(1.5, 4.0, N_PETALS),
    turns=_detail_rng.uniform(1.0, 2.4, N_PETALS), ph=_detail_rng.uniform(0, TAU, N_PETALS),
    drift=_detail_rng.uniform(-5, 6, N_PETALS),
)

# Ramas: la del columpio, que se arquea hacia la izquierda, y otras que suben.
MAIN = bezier((136, 28), (80, -6), (-10, 30), 80)
MAIN_HW = (2.6, 0.9)
_b2 = bezier((138, 20), (126, 6), (116, -6))
_b3 = bezier((144, 24), (156, 12), (176, 10))
_b4 = bezier(MAIN[26], (56, 2), (44, -4))
_b5 = bezier(MAIN[54], (16, 6), (8, -4))
BRANCHES = np.zeros(X.shape)
stroke(BRANCHES, MAIN, *MAIN_HW)
stroke(BRANCHES, _b2, 2.0, 1.0)
stroke(BRANCHES, _b3, 1.8, 0.8)
stroke(BRANCHES, _b4, 1.1, 0.45)
stroke(BRANCHES, _b5, 0.9, 0.4)


def _twigs(curve, count, hw):
    for _ in range(count):
        base = curve[int(rng.uniform(0.1, 0.95) * (len(curve) - 1))]
        a = math.radians(rng.uniform(35, 145))
        ln = rng.uniform(3, 9)
        d1 = np.array([math.cos(a), -math.sin(a)])
        a2 = a + math.radians(rng.uniform(-25, 25))
        d2 = np.array([math.cos(a2), -math.sin(a2)])
        mid = base + d1 * ln * 0.5
        stroke(BRANCHES, np.array([base, mid, mid + d2 * ln * 0.5]), hw, hw * 0.4)
        if rng.random() < 0.6:
            a3 = a + math.radians(rng.choice([-40, 40]))
            stroke(BRANCHES, np.array([mid, mid + np.array([math.cos(a3), -math.sin(a3)]) * rng.uniform(2, 4)]),
                   hw * 0.55, hw * 0.3)


_twigs(MAIN, 30, 0.55)
_twigs(_b2, 6, 0.5)
_twigs(_b3, 6, 0.45)
_twigs(_b4, 6, 0.4)
_twigs(_b5, 5, 0.4)
# La nieve se posa en el borde de arriba de cada rama.
_above = np.roll(BRANCHES, SS, axis=0)
_above[:SS] = 0
BRANCH_TOP = np.clip(BRANCHES - _above, 0, 1)

# Dónde cuelga el columpio: dos nudos bajo la rama principal.
_xs, _ys = MAIN[:, 0][::-1], MAIN[:, 1][::-1]
_s = np.linspace(0, 1, len(MAIN))[::-1]


def _attach(x):
    hw = MAIN_HW[0] + (MAIN_HW[1] - MAIN_HW[0]) * float(np.interp(x, _xs, _s))
    return x, float(np.interp(x, _xs, _ys)) + hw * 0.8


ATTACH = [_attach(88.0), _attach(101.0)]

# Las lloronas: una cortina de hebras finas a la izquierda (y unas pocas junto
# al tronco), que deja libre la ventana del centro donde cuelga el columpio.
STRANDS = []
_roots = [(MAIN, 0.45, 1.0, 17), (_b4, 0.0, 1.0, 5), (_b5, 0.0, 1.0, 6), (MAIN, 0.04, 0.15, 3),
          (_b3, 0.1, 1.0, 5)]
for curve, s_lo, s_hi, bunches in _roots:
    for _ in range(bunches):
        # Cada racimo son 3-5 hebras juntas, de largos parecidos.
        p = curve[int(rng.uniform(s_lo, s_hi) * (len(curve) - 1))]
        bx, by = p[0], max(p[1] - 1.0, 0.0)
        if bx < 58:
            tip = rng.uniform(36, 62)    # la cortina de la izquierda llega al lago
        elif 116 < bx < 131:
            tip = rng.uniform(32, 44)    # junto al tronco
        elif 149 < bx < 172:
            tip = rng.uniform(34, 50)    # al otro lado del tronco
        else:
            continue
        for _ in range(rng.integers(3, 6)):
            x0 = bx + rng.uniform(-2.2, 2.2)
            ln = tip + rng.uniform(-7, 5) - by
            STRANDS.append((x0, by, ln, rng.uniform(0.55, 0.95), rng.uniform(0.9, 2.2),
                            rng.uniform(0, 0.8), rng.uniform(0, TAU), rng.random()))

# La copa: más tupida arriba y junto al tronco, con un claro bajo el arco.
_edge = 21 + 12 * (1 - smooth(8, 58, X)) + 3 * smooth(110, 132, X)
CANOPY = (1 - smooth(_edge - 12, _edge + 5, Y + 14 * (fbm(X * 0.05, 3.1, 3) - 0.5)))
SUNSPOT = np.exp(-((X - 52) ** 2 / 600 + (Y - 6) ** 2 / 110))

# Rayos de sol: haces que bajan en diagonal desde arriba a la izquierda.
_phi = np.arctan2(X - 50, Y + 40)
RAYS = [s * np.exp(-((_phi - c) / w) ** 2) for c, w, s in
        ((0.14, 0.014, 0.6), (0.22, 0.011, 0.9), (0.29, 0.018, 1.0),
         (0.36, 0.010, 0.8), (0.44, 0.016, 0.9), (0.53, 0.012, 0.6))]
RAY_ENV = smooth(10, 22, Y) * (1 - smooth(52, 82, Y)) * (1 - smooth(120, 132, X))

# Destellos del agua, decididos por celda.
SPK_H = rng.random((ROWS, COLS))
SPK_PH = rng.random((ROWS, COLS))
SPK_T = rng.choice([0.75, 1.05, 1.5, 1.75, 2.1, 3.0], (ROWS, COLS))
_cy, _cx = np.mgrid[0:ROWS, 0:COLS] + 0.5
LAKE_CELL = LAKE.reshape(ROWS, SS, COLS, SS).mean(axis=(1, 3)) > 0.99
SUN_PATH = np.exp(-((_cx - 60 - 0.4 * (_cy - WATER)) ** 2) / 420)
VIGNETTE = 1 - 0.35 * (((_cx / COLS) - 0.5) ** 2 * 1.2 + ((_cy / ROWS) - 0.5) ** 2)

# Hojas que caen en otoño (y unas pocas verdes en verano).
N_FALL = 90
FALLERS = dict(
    t0=np.concatenate([rng.uniform(4.8, 9.2, N_FALL), [0.5, 1.6, 2.7, 3.6]]),
    dur=rng.uniform(2.6, 4.4, N_FALL + 4), x0=rng.uniform(4, 126, N_FALL + 4),
    y0=rng.uniform(6, 26, N_FALL + 4), land=rng.uniform(50, 103, N_FALL + 4),
    amp=rng.uniform(1.5, 4.5, N_FALL + 4), turns=rng.uniform(1.0, 2.6, N_FALL + 4),
    ph=rng.uniform(0, TAU, N_FALL + 4), drift=rng.uniform(-6, 5, N_FALL + 4),
    col=rng.integers(0, 4, N_FALL + 4),
)

# Copos de nieve: un 22 % cerca de la cámara, más grandes y rápidos.
N_FLAKES = 280
FLAKES = dict(
    x0=rng.uniform(-4, COLS + 4, N_FLAKES), ph=rng.random(N_FLAKES),
    end=rng.uniform(72, ROWS + 2, N_FLAKES), speed=rng.uniform(6, 11, N_FLAKES),
    near=rng.random(N_FLAKES) < 0.22, vis=rng.random(N_FLAKES), sway=rng.uniform(0, TAU, N_FLAKES),
)
FLAKES["speed"][FLAKES["near"]] *= 1.6

# Dos peces que saltan en verano: (inicio, x, y de la superficie, sentido).
LEAPS = [(2.2, 38.0, 60.0, 1), (4.2, 118.0, 56.0, -1)]
LEAP_DUR = 0.85


# ══ La niña ─────────────────────────────────────────────────────────────────
# Vista de espaldas: dos trenzas largas, polo rosado, short estampado y sandalias.
HAIR, HAIR_LIT = C(.11, .08, .07), C(.34, .24, .19)
SKIN, SKIN_SHADE = C(.98, .80, .66), C(.84, .62, .50)
SHIRT, SHIRT_SHADE = C(.99, .78, .88), C(.84, .60, .75)
SHORTS, SHORTS_SHADE = C(.66, .66, .72), C(.46, .46, .53)
SHORTS_DOT, SHORTS_INK = C(.94, .94, .97), C(.22, .22, .28)
SANDAL = C(.88, .72, .60)
HAIR_TIE, HAIR_TIE_L = C(.98, .42, .64), C(.52, .46, .96)   # una liga rosada y otra lila

WALK = ((-8.0, 113.0), (34.0, 100.0))      # entra por la esquina inferior izquierda
T_ENTER, T_ARRIVE = 1.0, 9.0               # camina
T_HOP, T_SEATED = 10.0, 10.8               # se sube al columpio
T_CALM = 10.0                              # el columpio casi quieto para recibirla
STEPS_PER_S = 2.4
GIRL_COLORS = 48                           # colores de la paleta reservados para ella


def _lit(cx, lit, shade, sl, width):
    """Luz por la izquierda: el color se oscurece hacia la derecha de la forma."""
    if shade is None:
        return lit
    return mix(lit, shade, smooth(cx - width * 0.2, cx + width * 0.9, X[sl]))


def paint_ellipse(img, cx, cy, rx, ry, lit, shade=None):
    sl = box(cx - rx - 1, cx + rx + 1, cy - ry - 1, cy + ry + 1)
    if sl is None:
        return
    q = np.hypot((X[sl] - cx) / rx, (Y[sl] - cy) / ry)
    cov = np.clip((1 - q) * min(rx, ry) * SS + 0.5, 0, 1)
    img[sl] = mix(img[sl], _lit(cx, lit, shade, sl, rx), cov)


def paint_limb(img, a, b, hw, lit, shade=None, pattern=None):
    """Una cápsula de a a b (brazos, piernas, torso)."""
    sl = box(min(a[0], b[0]) - hw - 1, max(a[0], b[0]) + hw + 1,
             min(a[1], b[1]) - hw - 1, max(a[1], b[1]) + hw + 1)
    if sl is None:
        return
    d, _ = segment_dist(X[sl], Y[sl], a[0], a[1], b[0], b[1])
    cov = np.clip((hw - d) * SS + 0.5, 0, 1)
    col = _lit((a[0] + b[0]) / 2, lit, shade, sl, hw)
    if pattern is not None:
        col = pattern(np.broadcast_to(col, cov.shape + (3,)), sl)
    img[sl] = mix(img[sl], col, cov)


def _print_at(ox, oy):
    """El estampado del short, pegado a la niña (no a la pantalla)."""
    def pattern(col, sl):
        n = vnoise((X[sl] - ox) * 1.6 + 300, (Y[sl] - oy) * 1.6)
        col = np.where((n > 0.68)[..., None], SHORTS_DOT, col)
        return np.where((n < 0.22)[..., None], SHORTS_INK, col)
    return pattern


def _braid(side):
    """Trenzado: franjas en diagonal que alternan pelo con luz y pelo en sombra."""
    def pattern(col, sl):
        band = np.floor((Y[sl] + 0.7 * side * X[sl]) / 0.9) % 2
        return np.where((band == 0)[..., None], HAIR_LIT * 1.15, HAIR)
    return pattern


def paint_head(img, cx, cy, s, sway):
    """La cabeza de espaldas, con raya al medio y dos trenzas: cada una nace con su
    liga arriba a un lado y cae por la espalda sobre el polo; sway (celdas) las mece."""
    paint_ellipse(img, cx, cy, 2.5 * s, 2.6 * s, HAIR_LIT, HAIR)
    paint_limb(img, (cx, cy - 2.5 * s), (cx, cy + 0.3 * s), 0.22 * s, mix(HAIR_LIT, SKIN_SHADE, 0.55))
    for side, tie in ((-1, HAIR_TIE_L), (1, HAIR_TIE)):
        top = (cx + side * 1.55 * s, cy - 0.4 * s)
        pts = [top,
               (cx + side * 2.05 * s + 0.25 * sway, cy + 1.6 * s),
               (cx + side * 2.15 * s + 0.65 * sway, cy + 3.8 * s),
               (cx + side * 2.05 * s + 1.00 * sway, cy + 5.8 * s)]
        for (a, b), hw in zip(zip(pts, pts[1:]), (0.55, 0.48, 0.42)):
            paint_limb(img, a, b, hw * s, HAIR_LIT, HAIR, _braid(side))
        tip = pts[-1]
        paint_limb(img, tip, (tip[0] + 0.2 * sway, tip[1] + 0.8 * s), 0.30 * s, HAIR)   # la puntita
        paint_ellipse(img, top[0], top[1], 0.62 * s, 0.62 * s, tie)


def girl_standing(img, fx, fy, s, phase, reach=0.0, ropes_at=None):
    """De pie o caminando; fx, fy = entre los pies. reach 0..1 sube las manos a las cuerdas."""
    lift = (max(0.0, math.sin(phase)) * 1.1 * s, max(0.0, -math.sin(phase)) * 1.1 * s)
    bob = abs(math.sin(phase)) * 0.35 * s
    y = fy - bob
    for side, up in zip((-1, 1), lift):
        hx = fx + side * 1.05 * s
        paint_limb(img, (hx, y - 3.6 * s), (hx, fy - up - 0.4 * s), 0.62 * s, SKIN, SKIN_SHADE)
        paint_ellipse(img, hx, fy - up, 0.8 * s, 0.45 * s, SANDAL)
    paint_limb(img, (fx, y - 6.0 * s), (fx, y - 5.4 * s), 2.25 * s, SHORTS, SHORTS_SHADE, _print_at(fx, y))
    ropes = ropes_at(y - 10.8 * s) if ropes_at else (fx, fx)
    for k, side in enumerate((-1, 1)):
        swing_arm = -side * math.sin(phase) * 0.6 * s
        down = (fx + side * 3.4 * s, y - 6.7 * s + swing_arm)
        up = (ropes[k] - side * 0.4, y - 10.8 * s)
        hand = (down[0] + (up[0] - down[0]) * reach, down[1] + (up[1] - down[1]) * reach)
        paint_limb(img, (fx + side * 2.5 * s, y - 10.0 * s), hand, 0.5 * s, SKIN, SKIN_SHADE)
    paint_limb(img, (fx, y - 10.4 * s), (fx, y - 8.6 * s), 2.4 * s, SHIRT, SHIRT_SHADE)
    for side in (-1, 1):
        paint_ellipse(img, fx + side * 2.35 * s, y - 10.0 * s, 1.05 * s, 0.95 * s, SHIRT, SHIRT_SHADE)
    paint_head(img, fx, y - 14.0 * s, s, 0.5 * math.sin(phase) * s)


def girl_seated(img, mx, my, t, ropes_at):
    """Sentada en el asiento (mx, my = centro del asiento), agarrada de las cuerdas."""
    pump = math.sin(TAU * t / 3.5)
    for side in (-1, 1):
        hx = mx + side * 1.15
        ln = 3.0 + 0.7 * pump
        paint_limb(img, (hx, my + 0.6), (hx + side * 0.2, my + ln), 0.62, SKIN, SKIN_SHADE)
        paint_ellipse(img, hx + side * 0.2, my + ln + 0.2, 0.75, 0.45, SANDAL)
    paint_limb(img, (mx, my - 2.6), (mx, my - 2.0), 2.25, SHORTS, SHORTS_SHADE, _print_at(mx, my))
    hy = my - 9.6
    for k, side in enumerate((-1, 1)):
        hand = (ropes_at(hy)[k] - side * 0.4, hy)
        paint_limb(img, (mx + side * 2.4, my - 8.0), hand, 0.5, SKIN, SKIN_SHADE)
        paint_ellipse(img, hand[0], hand[1], 0.6, 0.6, SKIN)
    paint_limb(img, (mx, my - 7.0), (mx, my - 5.2), 2.4, SHIRT, SHIRT_SHADE)
    for side in (-1, 1):
        paint_ellipse(img, mx + side * 2.35, my - 6.6, 1.05, 0.95, SHIRT, SHIRT_SHADE)
    paint_head(img, mx, my - 10.6, 1.0, -0.7 * pump)


def draw_girl(img, t, mode, ends):
    """Pinta a la niña. mode: "loop" (siempre en el columpio), "intro" (llega y se
    sube; nada desde T_SEATED) o "story" (las dos seguidas, para las vistas previas).
    Devuelve False si en ese instante no hay nada que pintar."""
    if mode == "story":
        mode = "intro" if t < T_SEATED else "loop"
    mx, my = (ends[0][0] + ends[1][0]) / 2, (ends[0][1] + ends[1][1]) / 2

    def ropes_at(y):
        return [ax + (ex - ax) * (y - ay) / (ey - ay) for (ax, ay), (ex, ey) in zip(ATTACH, ends)]

    if mode == "loop":
        girl_seated(img, mx, my, t, ropes_at)
        return True
    if t >= T_SEATED:
        return False
    stand_x = (ATTACH[0][0] + ATTACH[1][0]) / 2
    stand_y = SEAT_Y + 3.2
    if t >= T_HOP:
        k = float(smooth(T_HOP, T_SEATED, t))
        girl_seated(img, stand_x + (mx - stand_x) * k,
                    SEAT_Y + 0.8 + (my - SEAT_Y - 0.8) * k - 1.5 * math.sin(math.pi * k), t, ropes_at)
        return True
    if t >= T_ARRIVE:
        girl_standing(img, stand_x, stand_y, 1.0, 0.0, float(smooth(9.2, 9.9, t)), ropes_at)
        return True
    u = min(max((t - T_ENTER) / (T_ARRIVE - T_ENTER), 0.0), 1.0)
    (x0, y0), (x1, y1), (x2, y2) = WALK[0], WALK[1], (stand_x, stand_y)
    fx = (1 - u) ** 2 * x0 + 2 * (1 - u) * u * x1 + u ** 2 * x2
    fy = (1 - u) ** 2 * y0 + 2 * (1 - u) * u * y1 + u ** 2 * y2
    scale = 1.0 + 0.3 * min(max((fy - stand_y) / 30, 0.0), 1.0)   # más grande cerca de la cámara
    phase = TAU * STEPS_PER_S / 2 * (t - T_ENTER) if t > T_ENTER else 0.0
    girl_standing(img, fx, fy, scale, phase)
    return True


# ══ Dibujo por cuadro ───────────────────────────────────────────────────────
def splat(img, x, y, col, alpha=1.0, r=0.55):
    """Un punto suave en (x, y), en celdas: reparte el color entre las vecinas."""
    for iy in range(int(math.floor(y - r - 0.5)), int(math.ceil(y + r + 0.5)) + 1):
        for ix in range(int(math.floor(x - r - 0.5)), int(math.ceil(x + r + 0.5)) + 1):
            if 0 <= ix < COLS and 0 <= iy < ROWS:
                a = alpha * min(max(r + 0.5 - math.hypot(ix + 0.5 - x, iy + 0.5 - y), 0.0), 1.0)
                if a > 0:
                    img[iy, ix] = img[iy, ix] * (1 - a) + col * a


def swing(t):
    """Ángulo del columpio y dónde quedan los extremos del asiento."""
    # Casi quieto alrededor de T_CALM (cuando la niña se sube), amplio el resto del bucle.
    calm = ((1 + math.cos(TAU * (t - T_CALM) / LOOP)) / 2) ** 8
    th = math.radians(5.0 - 4.3 * calm) * math.sin(TAU * t / 3.5)
    return [(ax + (SEAT_Y - ay) * math.sin(th), ay + (SEAT_Y - ay) * math.cos(th)) for ax, ay in ATTACH]


def draw_swing(img, ends, sn):
    for (ax, ay), (ex, ey) in zip(ATTACH, ends):
        sl = box(min(ax, ex) - 1.5, max(ax, ex) + 1.5, ay - 1, ey + 1)
        d, h = segment_dist(X[sl], Y[sl], ax, ay, ex, ey)
        cov = np.clip((0.5 - d) * SS + 0.5, 0, 1)
        col = ROPE * (0.8 + 0.2 * np.sin(h * (ey - ay) * 3.2))[..., None]
        img[sl] = mix(img[sl], col, cov)
    (x1, y1), (x2, y2) = ends
    ln = math.hypot(x2 - x1, y2 - y1)
    dx, dy = (x2 - x1) / ln, (y2 - y1) / ln
    ax, ay, bx, by = x1 - dx * 2.2, y1 - dy * 2.2, x2 + dx * 2.2, y2 + dy * 2.2
    sl = box(min(ax, bx) - 2, max(ax, bx) + 2, min(ay, by) - 2, max(ay, by) + 2)
    px, py = X[sl], Y[sl]
    d, _ = segment_dist(px, py, ax, ay, bx, by)
    cov = np.clip((1.2 - d) * SS + 0.5, 0, 1)
    below = np.clip(((px - ax) * -dy + (py - ay) * dx) * 0.5 + 0.5, 0, 1)
    col = mix(WOOD_LIT, WOOD * 0.7, below)
    col = mix(col, SNOW, (1 - below) * sn.snow * 0.9)
    img[sl] = mix(img[sl], col, cov)


def draw_strands(img, t, sn):
    for k, (x0, y0, ln, w, amp, lag, ph, r) in enumerate(STRANDS):
        sway = amp * wind(t - lag) + 0.35 * math.sin(TAU * t / 3 + ph)
        sl = box(x0 - abs(sway) - w - 1.5, x0 + abs(sway) + w + 1.5, y0, y0 + ln)
        if sl is None:
            continue
        xx, yy = X[sl], Y[sl]
        s = np.clip((yy - y0) / ln, 0, 1)
        d = np.abs(xx - (x0 + sway * s ** 1.4))
        n = vnoise(k * 7.31 + 0 * xx, yy * 1.1)
        bead = vnoise(k * 3.17 + 90 + 0 * xx, yy * 2.6)
        leafy = smooth(-0.12, 0.12, sn.leaf * 1.3 - 0.3 * r - 0.4 * s * (1 - sn.leaf) - 0.15)
        ca, cb = CELL_A[sl], CELL_B[sl]
        wl = w * (0.6 + 0.8 * bead) * (0.85 + 0.3 * n)
        # hojas sueltas: algunas celdas quedan vacías y la punta se deshilacha
        holes = (ca > 0.18) & (s < 1 - 0.35 * cb)
        leaf_cov = np.clip((wl - d) * SS + 0.5, 0, 1) * leafy * holes
        # sin hojas queda una ramita fina; solo una o dos por racimo, para que no formen bandas
        twig_cov = (np.clip((0.36 - d) * SS + 0.5, 0, 1) * (1 - smooth(0.8, 1.0, s))
                    * (ca > 0.12) * (1.0 if r < 0.3 else 0.0))
        ak = smooth(4.2 + 1.1 * r, 5.8 + 1.1 * r, t) * (1 - smooth(11.6, 12.6, t))
        tone = np.clip(bead * 0.9 - 0.2 + 0.25 * (1 - s) + 0.6 * (cb - 0.5)
                       + 0.35 * (LEAF_FINE[sl] - 0.5), 0, 1) * (0.45 + 0.55 * sn.sun)
        # cada hojita de la hebra: sombra, hoja y su punta al sol
        col = ramp(tone, (0.0, 0.25, 0.75, 1.0),
                   (leafcol("dark", ak, sn.spr) * 1.6, leafcol("frond", ak, sn.spr), leafcol("frond_lit", ak, sn.spr),
                    mix(leafcol("frond_lit", ak, sn.spr), leafcol("hot", ak, sn.spr), 0.25)))
        img[sl] = mix(mix(img[sl], TWIG, twig_cov), col, leaf_cov)


def draw_fallers(img, t, sn):
    f = FALLERS
    for i in range(len(f["t0"])):
        green = i >= N_FALL
        age = t - f["t0"][i]
        if age < 0:
            continue
        u = age / f["dur"][i]
        wob = f["amp"][i] * math.sin(TAU * f["turns"][i] * min(u, 1.0) + f["ph"][i])
        x = f["x0"][i] + wob + f["drift"][i] * min(u, 1.0)
        col = SUMMER_LEAF if green else FALL_COLS[f["col"][i]]
        if u < 1:
            y = f["y0"][i] + (f["land"][i] - f["y0"][i]) * u
            flutter = 0.75 + 0.25 * math.sin(TAU * f["turns"][i] * 2 * u)
            splat(img, x, y, col * flutter)
            continue
        y = f["land"][i]
        rest = age - f["dur"][i]
        left, right = trunk_edges(y)
        if left - 1 < x < right + 1 and y < TRUNK_BASE:
            continue  # cayó detrás del tronco
        if WATER <= y < float(grass_edge(x)):
            alpha = 1 - smooth(0, 2.5, rest)  # flota, se aleja y se hunde
            x += 0.6 * rest
        elif green:
            alpha = 1 - smooth(0, 1.2, rest)
        else:
            alpha = 1 - smooth(11.0, 12.4, t)  # la nieve la tapa
        if alpha > 0.01:
            splat(img, x, y, col * 0.85, alpha)


def draw_petals(img, t):
    """Pétalos rosados que caen en primavera revoloteando y se deshacen en el suelo.
    El último termina justo a los 21 s, así el bucle no corta ninguno."""
    f = PETALS
    for i in range(N_PETALS):
        age = t - f["t0"][i]
        if age < 0:
            continue
        u = age / f["dur"][i]
        x = (f["x0"][i] + f["amp"][i] * math.sin(TAU * f["turns"][i] * min(u, 1.0) + f["ph"][i])
             + f["drift"][i] * min(u, 1.0))
        if u < 1:
            y = f["y0"][i] + (f["land"][i] - f["y0"][i]) * u
            splat(img, x, y, PETAL * (0.8 + 0.2 * math.sin(TAU * f["turns"][i] * 2 * u)))
            continue
        alpha = 1 - smooth(0, 0.6, age - f["dur"][i])
        if alpha > 0.01:
            splat(img, x, f["land"][i], PETAL * 0.85, alpha)


def draw_flakes(img, t, sn):
    f = FLAKES
    for i in range(N_FLAKES):
        alpha = float(smooth(f["vis"][i], f["vis"][i] + 0.05, sn.fall * 1.05))
        if alpha <= 0.01:
            continue
        span = f["end"][i] + 4
        y = ((f["ph"][i] + t * f["speed"][i] / span) % 1.0) * span - 4
        x = (f["x0"][i] + 1.4 * math.sin(TAU * t / 2.1 + f["sway"][i])
             + 0.5 * math.sin(TAU * t / 0.75 + 2 * f["sway"][i]))
        near = f["near"][i]
        splat(img, x, y, SNOW, alpha * (0.95 if near else 0.7), 0.85 if near else 0.5)


def draw_leaps(img, t):
    for t0, x0, y0, dr in LEAPS:
        u = (t - t0) / LEAP_DUR
        if 0 <= u <= 1:
            x, y = x0 + 8 * dr * u, y0 - 7 * math.sin(math.pi * u)
            tx, ty = 8 * dr, -7 * math.pi * math.cos(math.pi * u)
            tl = math.hypot(tx, ty)
            splat(img, x, y, FISH)
            splat(img, x - tx / tl, y - ty / tl, FISH * 0.8, 0.9)
        if 0 <= u < 0.35:
            for j in range(3):
                splat(img, x0 + dr * (j - 1) * 1.2, y0 - 3.5 * math.sin(math.pi * u / 0.35) * (1 - 0.25 * j),
                      SPARK, 0.6)


def leap_rings(t):
    """Anillos en el agua donde el pez sale y donde vuelve a entrar."""
    out = np.zeros(X.shape)
    for t0, x0, y0, dr in LEAPS:
        for te, xe in ((t0, x0), (t0 + LEAP_DUR, x0 + 8 * dr)):
            age = t - te
            if 0 <= age < 1.6:
                sl = box(xe - 14, xe + 14, y0 - 6, y0 + 6)
                r = 0.6 + 5.0 * age
                dist = np.hypot(X[sl] - xe, (Y[sl] - y0) / 0.38)
                out[sl] += np.exp(-((dist - r) ** 2) / 0.5) * (1 - age / 1.6) * 0.55
    return out


def draw_butterfly(img, t, frame):
    vis = float(1 - smooth(4.5, 5.5, t) + smooth(16.6, 17.4, t))
    if vis < 0.02:
        return
    x = 62 + 16 * math.sin(TAU * t / 7) + 4 * math.sin(TAU * t / 1.75 + 0.5)
    y = 64 + 4 * math.sin(TAU * t / 5.25 + 1.0) + 1.2 * math.sin(TAU * t / 0.75)
    if (frame // 2) % 2:
        splat(img, x - 0.75, y, BUTTERFLY, vis)
        splat(img, x + 0.75, y, BUTTERFLY, vis)
    else:
        splat(img, x, y, BUTTERFLY, vis)


def render(t, frame=0, girl=None):
    """Un cuadro, con la niña en el modo dado (None = solo el paisaje)."""
    return render_variants(t, frame, (girl,))[0]


def render_variants(t, frame, modes):
    """El mismo instante en varias versiones que solo difieren en la niña: la escena
    se calcula una vez y cada versión pinta su niña antes de los copos y las hojas.
    Una versión sin niña que pintar (la entrada, ya sentada) sale como None."""
    img, sn, ends = scene(t)
    outs = []
    for mode in modes:
        im = img.copy()
        if mode is not None and not draw_girl(im, t, mode, ends):
            outs.append(None)
            continue
        outs.append(finish(im, t, sn, frame))
    return outs


def scene(t):
    """Todo el paisaje en muestras sobremuestreadas, hasta los rayos de sol."""
    sn = seasons(t)
    wd = wind(t)

    # Cielo y bruma detrás de todo, con el resplandor del sol arriba.
    img = mix(env("sky_glow", sn), env("sky_top", sn), smooth(0, 24, Y))
    img = mix(img, env("sky_low", sn), smooth(20, 42, Y))
    img = mix(img, env("sky_glow", sn), SUNSPOT * (0.3 + 0.5 * sn.sun))

    # Colinas lejanas y la arboleda de la otra orilla.
    img = np.where(HILL[..., None], mix(env("hill", sn), env("sky_low", sn), 0.35), img)
    shore = mix(env("shore", sn), env("shore_lit", sn), np.clip((SHORE_TEX - 0.35) * 2, 0, 1))
    shore = mix(shore, env("sky_low", sn), 0.22)
    shore = mix(shore, SNOW * 0.95, (1 - smooth(0.5, 2.5, Y - SHORE_TOP)) * sn.win * 0.8)
    img = np.where(SHORE[..., None], shore, img)

    # El lago: la orilla reflejada, ondas que avanzan y el camino del sol.
    depth = np.clip((Y - WATER) / (GEDGE - WATER), 0, 1)
    lake = mix(env("lake_far", sn), env("lake_near", sn), depth ** 0.7)
    ripple = np.sin(TAU * (Y * 0.45 - t / 1.5) + 3 * LAKE_N) * (0.05 + 0.07 * depth) * (1 - 0.6 * sn.win)
    # Vetas: franjas claras y oscuras a lo largo del agua que respiran despacio.
    streak = (LAKE_STREAK - 0.5) * (0.65 + 0.35 * np.sin(TAU * t / 3.5 + X * 0.3))
    lake = lake * (1 + ripple + 0.30 * streak)[..., None]
    shine = smooth(0.70, 0.82, LAKE_STREAK + 0.06 * np.sin(TAU * t / 3.5 + X * 0.3)) * (1 - 0.5 * depth)
    lake = mix(lake, env("lake_far", sn) * 1.15, shine * 0.55)
    mirror = (Y - WATER) < (WATER - shore_top(X + 0.9 * np.sin(Y * 1.4 + TAU * t / 1.5))) * 0.85
    lake = np.where(mirror[..., None], mix(env("shore", sn), lake, 0.40), lake)
    path = np.exp(-((X - 60 - 0.4 * (Y - WATER)) ** 2) / 220) * sn.sun
    lake = lake + env("ray", sn) * (path * 0.40 * (0.75 + 0.25 * np.sin(TAU * (Y * 0.5 - t / 0.75))))[..., None]
    lake = lake + leap_rings(t)[..., None] * SPARK
    img = np.where(LAKE[..., None], lake, img)

    # El pasto: manchas de sol y sombra de la copa, hojas caídas y nieve.
    sh = (fbm((X + 0.7 * wd) * 0.07 + 3.0, Y * 0.11 + 4.4, 4) * 0.6
          + 0.42 * np.exp(-(((X - 85) / 70) ** 2 + ((Y - 100) / 12) ** 2))
          + 0.10 * smooth(118, 135, X))
    leafy = 0.15 + 0.85 * sn.leaf
    shadow = smooth(0.46, 0.58, sh) * leafy * (0.35 + 0.65 * sn.sun)
    lit = (1 - smooth(0.31, 0.42, sh)) * sn.sun * leafy
    bank = 1 - smooth(0, 2.5, Y - GEDGE)
    # Briznas: vetas verticales que se ven tanto al sol como en la sombra.
    g = env("grass", sn) * (0.72 + 0.18 * GRASS_TEX + 0.26 * GRASS_BLADE + 0.14 * CELL_B)[..., None]
    g = mix(g, env("grass_lit", sn) * (0.86 + 0.24 * GRASS_BLADE)[..., None], lit)
    shade = env("grass_shade", sn) * (0.55 + 0.90 * GRASS_BLADE + 0.30 * (CELL_A - 0.5))[..., None]
    g = mix(g, shade, shadow * 0.95)
    # Motas de sol que se cuelan entre las hojas y caen dentro de la sombra.
    fleck = smooth(0.70, 0.79, GRASS_FLECK + 0.06 * np.sin(TAU * t / 7 + X * 0.12)) * shadow * sn.sun
    g = mix(g, env("grass_lit", sn), fleck * 0.55)
    g = mix(g, shade, bank * 0.60)
    # Flores: las que ya abrieron, más oscuras bajo la sombra de la copa.
    fl = FL_T < sn.bloom
    g = np.where(fl[..., None], FL_C * (1 - 0.6 * shadow)[..., None], g)
    litter = LIT_H < sn.litter * (0.01 + 0.02 * smooth(50, 130, X))
    g = np.where(litter[..., None], LIT_C * (0.8 + 0.2 * GRASS_TEX)[..., None], g)
    cover = smooth(-0.04, 0.04, sn.snow * 1.3 - 0.15 - SNOW_N)
    snow = mix(SNOW, SNOW_SHADE, np.clip(smooth(0.5, 0.6, sh) * 0.6 + bank * 0.5, 0, 1))
    g = mix(g, snow * (0.96 + 0.06 * SNOW_T)[..., None], cover)
    ends = swing(t)
    cx = (ends[0][0] + ends[1][0]) / 2 + 3
    # La sombra del columpio: un óvalo oscuro de borde nítido que lo sigue.
    q = ((X - cx) / 9.5) ** 2 + ((Y - SHADOW_Y) / 1.7) ** 2
    dark = (1 - smooth(0.45, 1.2, q)) * (0.70 * sn.sun + 0.20)
    g = g * (1 - dark)[..., None] * (1 - 0.6 * TRUNK_AO)[..., None]
    img = np.where(GRASS[..., None], g, img)

    # Tronco, raíces y ramas (la nieve se posa encima en invierno).
    trunk = TRUNK_COL + (TRUNK_RIM * (0.25 + 0.75 * sn.sun))[..., None] * (BARK_LIT - BARK)
    img = mix(img, trunk, TRUNK)
    root = BARK * (0.70 + 0.60 * BRANCH_TEX)[..., None]
    root = mix(root, BARK_LIT, ROOT_TOP * (0.12 + 0.22 * sn.sun))
    img = mix(img, mix(root, SNOW, ROOT_TOP * sn.snow), ROOTS)
    img = mix(img, g, TUFT)
    bark = BRANCH * (0.60 + 0.80 * BRANCH_TEX)[..., None]
    bark = mix(bark, BARK_LIT, BRANCH_TOP * (0.25 + 0.45 * sn.sun))   # el sol en el lomo de la rama
    img = mix(img, mix(bark, SNOW, BRANCH_TOP * sn.snow), BRANCHES)

    draw_strands(img, t, sn)
    draw_swing(img, ends, sn)

    # La copa, que se mece con la brisa y se va quedando sin hojas.
    F = fbm((X + 0.6 * wd) * 0.12, Y * 0.14, 5)
    dens = CANOPY * 0.95 + (F - 0.5) * 1.2 + 0.16 * (CELL_A - 0.5) + 0.12 * (LEAF_FINE - 0.5)
    th = 0.42 + 1.3 * (1 - sn.leaf)
    cov = smooth(th - 0.025, th + 0.025, dens)
    tone = (0.44 + (F - 0.48) * 3.2 + 0.30 * (LEAF_TEX - 0.5) + 0.20 * (LEAF_FINE - 0.5)
            + 0.35 * SUNSPOT - 0.22 * Y / 30 + 0.30 * (CELL_B - 0.5))
    # Hondura entre racimos: el borde de cada mata de hojas queda en sombra.
    tone = np.clip(tone * (0.40 + 0.60 * smooth(th, th + 0.12, dens)), 0, 1)
    ak, sp = sn.aut, sn.spr
    cols = (leafcol("dark", ak, sp), leafcol("mid", ak, sp), leafcol("lit", ak, sp),
            mix(leafcol("lit", ak, sp), leafcol("hot", ak, sp), 0.25 + 0.45 * sn.sun))
    img = mix(img, ramp(tone, (0.0, 0.42, 0.80, 1.0), cols), cov)
    # Dónde puede destellar la copa: hojas tupidas y al sol.
    sn.canopy_hi = (cov * smooth(0.66, 0.90, tone)).reshape(ROWS, SS, COLS, SS).mean(axis=(1, 3))
    sn.canopy_cov = cov.reshape(ROWS, SS, COLS, SS).mean(axis=(1, 3))

    # Rayos de sol, que titilan despacio.
    rays = sum(r * (0.7 + 0.3 * math.sin(TAU * t / 5.25 + 1.7 * k)) for k, r in enumerate(RAYS)) * RAY_ENV
    img = img + env("ray", sn) * (rays * 0.42 * sn.sun * (1 - 0.8 * cov) * (1 - TRUNK))[..., None]
    return img, sn, ends


# ══ Gradación ────────────────────────────────────────────────────────────────
# Una curva en S hunde las sombras y sube las luces, la saturación aviva los
# colores y cada punto lleva su propio brillo, como los LED de una pantalla.
GRADE_S = 0.40
GRADE_SAT = 1.08
GRADE_JIT = 0.18
LUMA = np.array([0.299, 0.587, 0.114])


def grade(cell):
    c = np.clip(cell, 0, 1)
    c = c + GRADE_S * (c * c * (3 - 2 * c) - c)
    lum = (c @ LUMA)[..., None]
    c = lum + (c - lum) * GRADE_SAT
    return c * (1 + GRADE_JIT * (DOT_JIT - 0.5))[..., None]


def finish(img, t, sn, frame):
    """De muestras a celdas, con destellos, peces, mariposa, hojas y copos encima."""
    # De muestras a celdas: cada celda será un punto de la pantalla.
    cell = grade(img.reshape(ROWS, SS, COLS, SS, 3).mean(axis=(1, 3)))

    # Destellos en el agua, sobre todo bajo el camino del sol.
    prob = (0.05 + 0.42 * SUN_PATH) * (0.12 + 0.88 * sn.sun)
    blink = np.maximum(np.sin(TAU * (t / SPK_T + SPK_PH)), 0) ** 8
    spark = (LAKE_CELL & (SPK_H < prob)) * blink
    cell = mix(cell, SPARK, spark)

    # Destellos en la copa: hojas al sol que titilan.
    cblink = np.maximum(np.sin(TAU * (t / SPK_T + CANOPY_PH)), 0) ** 10
    cspark = (CANOPY_SPK < 0.12 * sn.canopy_hi * (0.3 + 0.7 * sn.sun)) * cblink
    cell = mix(cell, mix(SPARK, leafcol("hot", sn.aut, sn.spr), 0.35), cspark * 0.9)

    # Brotes en flor sobre la copa en primavera.
    bud = BLOSSOM_H < 0.07 * sn.spr * sn.leaf * sn.canopy_cov
    cell = np.where(bud[..., None], BLOSSOM_COLS[BLOSSOM_K] * (0.75 + 0.25 * sn.sun), cell)

    draw_leaps(cell, t)
    draw_butterfly(cell, t, frame)
    draw_fallers(cell, t, sn)
    draw_petals(cell, t)
    draw_flakes(cell, t, sn)

    return np.clip(cell * VIGNETTE[..., None], 0, 1)


def to_u8(cell):
    return (cell * 255 + 0.5).astype(np.uint8)


# ══ Salidas ─────────────────────────────────────────────────────────────────
def led(cell, px=5):
    """Vista previa con puntos redondos, como se verá en la tarjeta."""
    yy, xx = np.mgrid[0:px, 0:px] + 0.5
    dot = np.clip(px * 0.42 - np.hypot(xx - px / 2, yy - px / 2) + 0.5, 0, 1)
    big = np.kron(cell, np.ones((px, px, 1)))
    mask = np.tile(dot, (ROWS, COLS))[..., None]
    return big * mask + big * 0.12 * (1 - mask)


def write_sheet(path, times):
    tiles = [to_u8(led(render(t, int(t * FPS), "story"))) for t in times]
    per_row = 4
    h, w = tiles[0].shape[:2]
    rows = math.ceil(len(tiles) / per_row)
    sheet = np.zeros((rows * h, per_row * w, 3), np.uint8)
    for i, tile in enumerate(tiles):
        r, c = divmod(i, per_row)
        sheet[r * h:(r + 1) * h, c * w:(c + 1) * w] = tile
    Image.fromarray(sheet).save(path)
    print(f"hoja de contactos: {path}")


def _nearest(rgb, palette):
    """Índice del color de la paleta más cercano a cada píxel (rgb: N x 3)."""
    uniq, inv = np.unique(rgb.astype(np.int32), axis=0, return_inverse=True)
    d = ((uniq[:, None, :] - palette[None, :, :].astype(np.int32)) ** 2).sum(axis=2)
    return d.argmin(axis=1)[inv.ravel()].astype(np.uint8)


def _lzw(indices):
    """Compresión LZW de GIF con códigos de 8 bits mínimos (ancho variable, LSB primero)."""
    clear, eoi = 256, 257
    out, buf, nbits = bytearray(), 0, 0

    def emit(code, width):
        nonlocal buf, nbits
        buf |= code << nbits
        nbits += width
        while nbits >= 8:
            out.append(buf & 0xFF)
            buf >>= 8
            nbits -= 8

    width, next_code, table = 9, eoi + 1, {}
    emit(clear, width)
    prefix = indices[0]
    for px in indices[1:]:
        code = table.get((prefix, px))
        if code is not None:
            prefix = code
            continue
        emit(prefix, width)
        if next_code < 4096:
            table[(prefix, px)] = next_code
            next_code += 1
            if next_code > (1 << width):
                width += 1
        else:  # tabla llena: se empieza de nuevo
            emit(clear, width)
            width, next_code, table = 9, eoi + 1, {}
        prefix = px
    emit(prefix, width)
    emit(eoi, width)
    if nbits:
        out.append(buf & 0xFF)
    return bytes(out)


def _write_layer(path, frames, palette, loop):
    """Una capa con fondo transparente (índice 255) que se limpia en cada cuadro.

    Se escribe a mano: Pillow le pone una tabla de color a cada cuadro (768 bytes
    de más por cuadro) y corrompe el archivo si un cuadro queda vacío."""
    pal = bytes(int(v) for v in palette.reshape(-1)) + b"\x00\x00\x00" * (256 - len(palette))
    out = bytearray(b"GIF89a")
    out += struct.pack("<HHBBB", COLS, ROWS, 0xF7, 255, 0)  # tabla global de 256 colores
    out += pal
    if loop:  # sin esta extensión el GIF se reproduce una sola vez
        out += b"\x21\xFF\x0BNETSCAPE2.0\x03\x01\x00\x00\x00"
    delay = round(100 / FPS)
    for rgb, mask in frames:
        if mask.any():
            ys, xs = np.where(mask)
            top, left = int(ys.min()), int(xs.min())
            sub = mask[top:ys.max() + 1, left:xs.max() + 1]
            idx = np.full(sub.shape, 255, np.uint8)
            idx[sub] = _nearest(rgb[top:ys.max() + 1, left:xs.max() + 1][sub], palette)
        else:  # cuadro vacío: un punto transparente
            top, left, idx = 0, 0, np.full((1, 1), 255, np.uint8)
        # Control gráfico: borrar a transparente al terminar el cuadro (disposal 2).
        out += b"\x21\xF9\x04\x09" + struct.pack("<H", delay) + b"\xFF\x00"
        out += b"\x2C" + struct.pack("<HHHHB", left, top, idx.shape[1], idx.shape[0], 0)
        data = _lzw(idx.ravel().tolist())
        out += b"\x08" + b"".join(bytes([len(data[i:i + 255])]) + data[i:i + 255]
                                  for i in range(0, len(data), 255)) + b"\x00"
    out += b"\x3B"
    path.write_bytes(bytes(out))


def write_gifs():
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise SystemExit("hace falta ffmpeg en el PATH para armar los GIF")
    n_intro = int(math.ceil(T_SEATED * FPS)) + 1   # el último ya es transparente
    bases, loops, intros = [], [], []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for i in range(FRAMES):
            modes = (None, "loop", "intro") if i < n_intro else (None, "loop")
            out = render_variants(i / FPS, i, modes)
            base, loop = to_u8(out[0]), to_u8(out[1])
            Image.fromarray(base).save(tmp / f"b_{i:04d}.png")
            Image.fromarray(loop).save(tmp / f"l_{i:04d}.png")
            bases.append(base)
            loops.append(loop)
            if i < n_intro:
                intros.append(None if out[2] is None else to_u8(out[2]))
            if i % 60 == 0:
                print(f"  cuadro {i}/{FRAMES}")
        # Una sola paleta de 255 colores para las tres capas (el índice 255 queda
        # para la transparencia). La niña es tan chica que en una paleta sacada
        # del cuadro entero sus colores no entran: se le reservan los suyos.
        girl_px = [loops[i][np.any(loops[i] != bases[i], axis=2)] for i in range(FRAMES)]
        girl_px += [w[np.any(w != bases[i], axis=2)] for i, w in enumerate(intros) if w is not None]
        girl_px = np.concatenate(girl_px)
        quant = Image.fromarray(girl_px[:, None, :]).quantize(GIRL_COLORS, Image.Quantize.MEDIANCUT)
        girl_pal = np.array(quant.getpalette()[:GIRL_COLORS * 3], np.uint8).reshape(-1, 3)
        scene_png = tmp / "scene_palette.png"
        subprocess.run([
            ffmpeg, "-v", "error", "-y", "-framerate", str(FPS), "-i", str(tmp / "b_%04d.png"),
            "-vf", f"palettegen=max_colors={255 - GIRL_COLORS}:stats_mode=full:reserve_transparent=0",
            str(scene_png)], check=True)
        scene_pal = np.array(Image.open(scene_png).convert("RGB")).reshape(-1, 3)
        palette = np.unique(np.concatenate([scene_pal, girl_pal]), axis=0)[:255]
        pal_png = tmp / "palette.png"
        padded = np.concatenate([palette, np.repeat(palette[:1], 256 - len(palette), axis=0)])
        Image.fromarray(padded.reshape(16, 16, 3)).save(pal_png)
        # Tramado ordenado: lo que no se mueve queda idéntico entre cuadros y el
        # GIF solo guarda lo que cambia.
        subprocess.run([
            ffmpeg, "-v", "error", "-y", "-framerate", str(FPS), "-i", str(tmp / "b_%04d.png"),
            "-i", str(pal_png), "-lavfi", "paletteuse=dither=bayer:bayer_scale=3:diff_mode=rectangle",
            "-loop", "0", str(OUT)], check=True)

    # El paisaje tal como quedó en el GIF: con esos colores exactos la entrada
    # tapa a la niña de la capa en bucle mientras la otra va llegando.
    gif = Image.open(OUT)
    girl_layer, intro_layer = [], []
    for i in range(FRAMES):
        seated = np.any(loops[i] != bases[i], axis=2)
        girl_layer.append((loops[i], seated))
        if i >= n_intro:
            continue
        if intros[i] is None:
            intro_layer.append((loops[i], np.zeros_like(seated)))   # ya está sentada: transparente
            continue
        gif.seek(i)
        shown = np.array(gif.convert("RGB"))
        here = np.any(intros[i] != bases[i], axis=2)
        intro_layer.append((np.where(here[..., None], intros[i], shown), here | seated))
    _write_layer(OUT_GIRL, girl_layer, palette, loop=True)
    _write_layer(OUT_INTRO, intro_layer, palette, loop=False)
    for path in (OUT, OUT_GIRL, OUT_INTRO):
        print(f"escrito {path.relative_to(ROOT)} ({path.stat().st_size:,} bytes)")
    print(f"{COLS}x{ROWS} puntos, {FRAMES} cuadros a {FPS} fps")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sheet", type=Path, help="escribe una hoja de contactos en esta ruta")
    ap.add_argument("--no-gif", action="store_true", help="no armar los GIF")
    args = ap.parse_args()
    if args.sheet:
        write_sheet(args.sheet, [2.0, 5.0, 8.5, 9.8, 10.4, 13.0, 16.0, 19.8])
    if not args.no_gif:
        write_gifs()


if __name__ == "__main__":
    main()
