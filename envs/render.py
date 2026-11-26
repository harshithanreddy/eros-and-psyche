"""Frame renderer. Uses PIL (no display needed) so it works headless and for GIFs.

Colours: Psyche = pink circle, Eros = gold circle, pits = dark red (shown only
in the 'god view' used for GIFs, since Psyche herself cannot see them).
"""
import numpy as np
from PIL import Image, ImageDraw

CELL = 56
COL = {
    "bg": (24, 22, 38), "floor": (58, 54, 82), "wall": (14, 12, 22),
    "pit": (110, 24, 40), "exit": (64, 150, 96), "grid": (40, 38, 60),
    "psyche": (240, 130, 190), "eros": (245, 200, 70), "text": (230, 230, 240),
}
SIGNAL_COL = [(240, 90, 90), (90, 200, 120), (90, 150, 240), (230, 200, 90)]


def draw_frame(env, caption=""):
    h, w = env.h, env.w
    img = Image.new("RGB", (w * CELL, h * CELL + 28), COL["bg"])
    d = ImageDraw.Draw(img)
    for r in range(h):
        for c in range(w):
            x0, y0 = c * CELL, r * CELL
            box = [x0, y0, x0 + CELL - 1, y0 + CELL - 1]
            if env.walls[r, c]:
                col = COL["wall"]
            elif env.pits[r, c]:
                col = COL["pit"]
            elif env.exits[r, c]:
                col = COL["exit"]
            else:
                col = COL["floor"]
            d.rectangle(box, fill=col, outline=COL["grid"])
            if env.cand[r, c] and not env.pits[r, c]:
                d.ellipse([x0 + 22, y0 + 22, x0 + 34, y0 + 34], outline=(90, 80, 120))
    for name, off in (("psyche", -8), ("eros", 8)):
        r, c = env.pos[name]
        cx, cy = c * CELL + CELL // 2 + off, r * CELL + CELL // 2
        d.ellipse([cx - 14, cy - 14, cx + 14, cy + 14], fill=COL[name], outline=(255, 255, 255))
        d.text((cx - 3, cy - 5), name[0].upper(), fill=(20, 20, 20))
    # last signal indicator
    if env.last_signal < 4:
        d.rectangle([4, h * CELL + 6, 24, h * CELL + 22], fill=SIGNAL_COL[env.last_signal])
    d.text((32, h * CELL + 8), f"t={env.t}  signal={env.last_signal if env.last_signal < 4 else '-'}  {caption}",
           fill=COL["text"])
    return np.array(img)


def save_gif(frames, path, fps=4):
    imgs = [Image.fromarray(f) for f in frames]
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=int(1000 / fps), loop=0)


def draw_plate_frame(env, caption=""):
    """Level 2 renderer: plates (yellow ring), doors (brown, outlined green when open), one-way arrows."""
    L, h, w = env.layout, env.h, env.w
    open_ = env.open_doors()
    img = Image.new("RGB", (w * CELL, h * CELL + 28), COL["bg"])
    d = ImageDraw.Draw(img)
    arrows = {0: "^", 1: "v", 2: "<", 3: ">"}
    for r in range(h):
        for c in range(w):
            x0, y0 = c * CELL, r * CELL
            box = [x0, y0, x0 + CELL - 1, y0 + CELL - 1]
            if L.walls[r, c]:
                col = COL["wall"]
            elif L.exits[r, c]:
                col = COL["exit"]
            elif L.door[r, c] >= 0:
                col = (120, 80, 40) if int(L.door[r, c]) not in open_ else (70, 60, 50)
            else:
                col = COL["floor"]
            d.rectangle(box, fill=col, outline=COL["grid"])
            if L.door[r, c] >= 0 and int(L.door[r, c]) in open_:
                d.rectangle([x0 + 3, y0 + 3, x0 + CELL - 5, y0 + CELL - 5], outline=(110, 220, 130), width=2)
            if L.plate[r, c] >= 0:
                lit = int(L.plate[r, c]) in open_
                d.ellipse([x0 + 12, y0 + 12, x0 + CELL - 14, y0 + CELL - 14],
                          outline=(250, 220, 90), width=3, fill=(120, 100, 40) if lit else None)
            if L.oneway[r, c] >= 0:
                d.text((x0 + CELL // 2 - 3, y0 + CELL // 2 - 5), arrows[int(L.oneway[r, c])], fill=(255, 140, 90))
    for name, off in (("psyche", -8), ("eros", 8)):
        r, c = env.pos[name]
        cx, cy = c * CELL + CELL // 2 + off, r * CELL + CELL // 2
        d.ellipse([cx - 14, cy - 14, cx + 14, cy + 14], fill=COL[name], outline=(255, 255, 255))
        d.text((cx - 3, cy - 5), name[0].upper(), fill=(20, 20, 20))
    if env.last_signal < 4:
        d.rectangle([4, h * CELL + 6, 24, h * CELL + 22], fill=SIGNAL_COL[env.last_signal])
    d.text((32, h * CELL + 8), f"t={env.t}  signal={env.last_signal if env.last_signal < 4 else '-'}  {caption}",
           fill=COL["text"])
    return np.array(img)


def draw_box_frame(env, caption=""):
    """Level 3 renderer: lever (orange ring), door (brown / red when sealed), box (purple square)."""
    from envs.box_rules import SEALED, RELEASED
    L, h, w = env.layout, env.h, env.w
    img = Image.new("RGB", (w * CELL, h * CELL + 28), COL["bg"])
    d = ImageDraw.Draw(img)
    for r in range(h):
        for c in range(w):
            x0, y0 = c * CELL, r * CELL
            box = [x0, y0, x0 + CELL - 1, y0 + CELL - 1]
            col = COL["wall"] if L.walls[r, c] else COL["exit"] if L.exits[r, c] else COL["floor"]
            if (r, c) == L.door:
                col = (150, 40, 40) if env.flag == SEALED else (120, 80, 40)
            d.rectangle(box, fill=col, outline=COL["grid"])
            if (r, c) == L.lever:
                d.ellipse([x0 + 12, y0 + 12, x0 + CELL - 14, y0 + CELL - 14], outline=(250, 160, 60), width=3,
                          fill=(110, 80, 30) if env.flag == RELEASED else None)
            if (r, c) == L.box:
                d.rectangle([x0 + 14, y0 + 14, x0 + CELL - 16, y0 + CELL - 16], fill=(120, 70, 160), outline=(210, 170, 240))
    for name, off in (("psyche", -8), ("eros", 8)):
        r, c = env.pos[name]
        cx, cy = c * CELL + CELL // 2 + off, r * CELL + CELL // 2
        d.ellipse([cx - 14, cy - 14, cx + 14, cy + 14], fill=COL[name], outline=(255, 255, 255))
        d.text((cx - 3, cy - 5), name[0].upper(), fill=(20, 20, 20))
    sig = env.last_signal if env.last_signal < env.n_signals else "-"
    d.text((8, h * CELL + 8), f"t={env.t}  signal={sig}  door={['open','released','SEALED'][env.flag]}  {caption}", fill=COL["text"])
    return np.array(img)
