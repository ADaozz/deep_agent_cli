"""Offline helper to bake a pixel-art PNG into a 24x24 palette+grid for agent/companion/pixel_icon.py.

Requires Pillow (optional, dev-only): ``python examples/bake_companion_icon.py <image.png> [size=24] [colors=24]``
"""

from __future__ import annotations

import sys
from pathlib import Path


def bake(path: Path, size: int = 24, max_colors: int = 24) -> tuple[dict[str, str], tuple[str, ...]]:
    from PIL import Image

    im = Image.open(path).convert("RGBA")
    w, h = im.size
    px = im.load()
    # Flood-fill exterior near-white / transparent background from edges.
    bg = [[False] * w for _ in range(h)]
    stack = [(0, x) for x in range(w)] + [(h - 1, x) for x in range(w)] + [(y, 0) for y in range(h)] + [(y, w - 1) for y in range(h)]
    while stack:
        y, x = stack.pop()
        if y < 0 or y >= h or x < 0 or x >= w or bg[y][x]:
            continue
        r, g, b, a = px[x, y]
        if a >= 128 and not (r > 235 and g > 235 and b > 235):
            continue
        bg[y][x] = True
        stack.extend(((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)))

    xs = [x for y in range(h) for x in range(w) if not bg[y][x]]
    ys = [y for y in range(h) for x in range(w) if not bg[y][x]]
    if not xs:
        raise ValueError("Image has no non-background pixels")
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    for y in range(h):
        for x in range(w):
            if bg[y][x]:
                px[x, y] = (0, 0, 0, 0)
    cropped = im.crop((x0, y0, x1 + 1, y1 + 1))
    side = max(cropped.width, cropped.height)
    sq = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    sq.paste(cropped, ((side - cropped.width) // 2, (side - cropped.height) // 2))
    # Premultiplied-alpha BOX downsample so transparent black never darkens edges.
    small = sq.resize((size, size), Image.Resampling.BOX)
    opaque_coords = []
    opaque_rgb = []
    spx = small.load()
    for y in range(size):
        for x in range(size):
            r, g, b, a = spx[x, y]
            if a >= 115:
                opaque_coords.append((x, y))
                opaque_rgb.append((r, g, b))
    strip = Image.new("RGB", (len(opaque_rgb), 1))
    strip.putdata(opaque_rgb)
    q = strip.quantize(colors=max_colors, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)
    raw_pal = q.getpalette()[: max_colors * 3]
    indices = list(q.getdata())
    chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
    used = sorted(set(indices))
    keymap = {idx: chars[i] for i, idx in enumerate(used)}
    palette = {
        keymap[idx]: f"#{raw_pal[idx * 3]:02x}{raw_pal[idx * 3 + 1]:02x}{raw_pal[idx * 3 + 2]:02x}"
        for idx in used
    }
    grid = [["."] * size for _ in range(size)]
    for (x, y), idx in zip(opaque_coords, indices):
        grid[y][x] = keymap[idx]
    return palette, tuple("".join(row) for row in grid)


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python examples/bake_companion_icon.py <image.png> [size=24] [colors=24]")
        raise SystemExit(2)
    path = Path(sys.argv[1])
    size = int(sys.argv[2]) if len(sys.argv) > 2 else 24
    colors = int(sys.argv[3]) if len(sys.argv) > 3 else 24
    palette, rows = bake(path, size=size, max_colors=colors)
    print("palette =", palette)
    print("rows = (")
    for row in rows:
        print(f"    {row!r},")
    print(")")


if __name__ == "__main__":
    main()
