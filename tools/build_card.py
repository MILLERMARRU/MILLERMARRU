"""Build the profile card SVGs (dark_mode.svg / light_mode.svg).

La tarjeta es solo el paisaje animado: un sauce junto al lago que pasa por las
estaciones y una niña que llega al columpio y se queda columpiándose. Los GIF
los escribe tools/build_lakeside.py; aquí solo se apilan dentro de una
"pantalla LED" vectorial. Las dos tarjetas son iguales: el paisaje no cambia
con el tema de GitHub.

THEMES, ADVANCE y LINE_MID se quedan aquí porque build_links.py y
build_pacman.py toman de este módulo la paleta y las medidas de la letra.

Usage:
    python tools/build_card.py
"""

from __future__ import annotations

import base64
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Capas del paisaje, de abajo hacia arriba. Las tres arrancan juntas al cargar
# la página: el paisaje y la niña en el columpio se repiten sin fin, y la
# entrada (la niña llegando) se reproduce una sola vez y queda transparente.
LAYERS = [
    ROOT / "assets" / "lakeside.gif",
    ROOT / "assets" / "lakeside_girl.gif",
    ROOT / "assets" / "lakeside_girl_intro.gif",
]

# --- Type metrics (shared) --------------------------------------------------
# Consolas advances 0.55em per glyph; the generic monospace fallback advances
# 0.60em. Re-declaring Consolas at size-adjust:109% lands it on
# 0.55 * 1.09 = 0.5995, so both paths measure the same. Verified in-browser
# with getComputedTextLength(), not assumed.
ADVANCE = 0.5995

# A line's glyph box runs ~1.0em above its baseline and ~0.3em below (measured
# in-browser with getBBox on the tspans), so its middle sits 0.35em above it.
LINE_MID = 0.35

THEMES = {
    "dark": {
        "bg": "#161b22", "fg": "#c9d1d9",
        "key": "#c084fc", "value": "#a5d6ff",
        "add": "#3fb950", "del": "#f85149", "dots": "#616e7f",
    },
    "light": {
        "bg": "#ffffff", "fg": "#24292f",
        "key": "#7e22ce", "value": "#0550ae",
        "add": "#1a7f37", "del": "#cf222e", "dots": "#8c959f",
    },
}

# ══ Pantalla LED ─────────────────────────────────────────────────────────────
# Cada píxel del GIF es un punto redondo: los GIF se estiran al tamaño de la
# tarjeta y encima va una rejilla oscura con un agujero circular por celda. Así
# los puntos son vectoriales (nítidos a cualquier zoom) y los GIF pueden ser
# diminutos. Una copia difuminada encima, en modo "screen", es la bruma que
# rellena lo oscuro entre los puntos.
PITCH = 6.0            # px por punto: 170 x 105 puntos dan una tarjeta de 1020 x 630
CARD_RX = 15
SCREEN_BG = "#0a0e0c"
DOT_FILL = 0.86        # diámetro del punto / paso de la rejilla
GRID_OPACITY = 0.82    # lo que tapa la rejilla entre puntos
HAZE_BLUR = 5.0        # px
HAZE_OPACITY = 0.38


def gif_size(path: Path) -> tuple[bytes, int, int]:
    """Los bytes de un GIF y su tamaño en celdas (= puntos de la pantalla)."""
    if not path.exists():
        raise SystemExit(f"falta {path.relative_to(ROOT)}: corre tools/build_lakeside.py")
    data = path.read_bytes()
    if data[:6] not in (b"GIF87a", b"GIF89a"):
        raise SystemExit(f"{path.relative_to(ROOT)} no es un GIF")
    # La cabecera de un GIF guarda ancho y alto en 2 bytes little-endian cada uno.
    return data, int.from_bytes(data[6:8], "little"), int.from_bytes(data[8:10], "little")


def build() -> str:
    layers = [gif_size(p) for p in LAYERS]
    cols, rows = layers[0][1], layers[0][2]
    for path, (_, c, r) in zip(LAYERS, layers):
        if (c, r) != (cols, rows):
            raise SystemExit(f"{path.name} mide {c}x{r}, se esperaba {cols}x{rows}")

    w, h = cols * PITCH, rows * PITCH
    rad, mid = PITCH * DOT_FILL / 2, PITCH / 2
    hole = (f"M{mid - rad:.4f} {mid:g}a{rad:.4f} {rad:.4f} 0 1 0 {2 * rad:.4f} 0"
            f"a{rad:.4f} {rad:.4f} 0 1 0 {-2 * rad:.4f} 0Z")
    area = f'width="{w:g}" height="{h:g}"'
    images = "\n".join(
        f'<image {area} preserveAspectRatio="none" href="data:image/gif;base64,'
        f'{base64.b64encode(data).decode("ascii")}"/>'
        for data, _, _ in layers
    )
    return f"""<?xml version='1.0' encoding='UTF-8'?>
<svg xmlns="http://www.w3.org/2000/svg" width="{w:g}px" height="{h:g}px" viewBox="0 0 {w:g} {h:g}">
<defs>
<clipPath id="card"><rect {area} rx="{CARD_RX}"/></clipPath>
<pattern id="dots" width="{PITCH:g}" height="{PITCH:g}" patternUnits="userSpaceOnUse">
<path fill="{SCREEN_BG}" fill-rule="evenodd" d="M0 0H{PITCH:g}V{PITCH:g}H0Z{hole}"/>
</pattern>
<filter id="haze" x="-5%" y="-5%" width="110%" height="110%"><feGaussianBlur stdDeviation="{HAZE_BLUR:g}"/></filter>
</defs>
<g clip-path="url(#card)">
<rect {area} fill="{SCREEN_BG}"/>
<g id="scene">
{images}
</g>
<rect {area} fill="url(#dots)" fill-opacity="{GRID_OPACITY:g}"/>
<use href="#scene" filter="url(#haze)" opacity="{HAZE_OPACITY:g}" style="mix-blend-mode:screen"/>
</g>
</svg>
"""


def main() -> None:
    for path in LAYERS:
        data, cols, rows = gif_size(path)
        print(f"layer    : {path.name} {cols}x{rows} ({len(data):,} bytes)")
    card = build()
    for name in THEMES:
        out = ROOT / f"{name}_mode.svg"
        out.write_text(card, encoding="utf-8")
        print(f"wrote {out.name} ({out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
