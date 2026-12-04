#!/usr/bin/env python3
"""Draw the speed chart of the README and of posts: animated SVG (light, dark), PNG and GIF.

    docker run --rm -v "$PWD:/r" -w /r --entrypoint python3 vllm/vllm-openai:qwen4 docs/assets/make_speed_chart.py

Needs Pillow and ffmpeg (both in the vLLM image). Every number comes from a results/ folder named below.
"""
import math
import os
import subprocess
import tempfile

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
W, H = 1200, 675

# (group label, [(series, value, shown text)]); series: ours | tq | stock
PANELS = [
    ("vs stock vLLM", "thinking on, default sampling",  # results/stock-fp8-mtp3-ctx32k, i03-dflash2-all-full
     [("1 user", [("stock", 140, "140"), ("ours", 313, "313")]),
      ("8 users", [("stock", 270, "270"), ("ours", 815, "815")])]),
    ("vs tqLLM 2.0.0", "thinking off, same card and client",  # results/x01-vs-tqllm
     [("1 user, greedy", [("tq", 272, "272"), ("ours", 385, "385")]),
      ("1 user, sampling", [("tq", 155, "155"), ("ours", 357, "357")]),
      ("8 users", [("tq", 160, "160"), ("ours", 707, "707")])]),
]
NAMES = {"ours": "qwen4-fast", "tq": "tqLLM 2.0.0", "stock": "stock vLLM"}
THEMES = {  # validated with the dataviz palette checker: categorical slots 1-3, light and dark steps
    "light": {"bg": "#ffffff", "text": "#191919", "muted": "#666666", "grid": "#e6e6e6",
              "ours": "#257de0", "tq": "#f47230", "stock": "#00b894"},
    "dark": {"bg": "#191919", "text": "#efefef", "muted": "#9c9c9c", "grid": "#333333",
             "ours": "#338ced", "tq": "#e76624", "stock": "#00a888"},
}
X0, X1, VMAX = 250, 1090, 900          # bar start, bar end at VMAX tok/s
BAR, INNER, GROUP, HEAD = 22, 4, 14, 50
TITLE = "Qwen4-35B-A3B on one RTX 6000 Ada"
SUB = "Decode tok/s, higher is better. Same 8 prompts, 1,024 tokens each. 8 users: end-to-end sum."
FOOT = "github.com/extra2byte/qwen4-fast  ·  raw log for every number"


def layout():
    """Positions of everything, shared by the SVG and the raster frames."""
    items, y = [], 196
    for n, (title, cond, groups) in enumerate(PANELS):
        y += 14 if n else 0
        items.append(("head", y, title, cond))
        y += HEAD - 18
        for label, bars in groups:
            gy = y
            base = next(v for s, v, _ in bars if s != "ours")
            for s, v, txt in bars:
                speed = f"{v / base:.1f}×" if s == "ours" else ""
                items.append(("bar", y, s, v, txt, speed))
                y += BAR + INNER
            items.append(("label", gy + (len(bars) * (BAR + INNER) - INNER) / 2, label))
            y += GROUP - INNER
        y += 12
    return items, y


def bx(v):
    return X0 + (X1 - X0) * v / VMAX


def svg(theme):
    t = THEMES[theme]
    items, y_end = layout()
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" '
           f'aria-label="{TITLE}: qwen4-fast against stock vLLM and tqLLM 2.0.0">',
           "<style>",
           "text{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif}",
           ".bar{transform-box:fill-box;transform-origin:left center;animation:grow 1.1s cubic-bezier(.2,.8,.2,1) both}",
           ".val{animation:fade .5s ease-out both}",
           "@keyframes grow{from{transform:scaleX(0)}to{transform:scaleX(1)}}",
           "@keyframes fade{from{opacity:0}to{opacity:1}}",
           "@media (prefers-reduced-motion:reduce){.bar,.val{animation:none}}",
           "</style>",
           f'<rect width="{W}" height="{H}" fill="{t["bg"]}"/>',
           f'<text x="48" y="62" font-size="34" font-weight="700" fill="{t["text"]}">{TITLE}</text>',
           f'<text x="48" y="96" font-size="19" fill="{t["muted"]}">{SUB}</text>']
    lx = 48
    for s in ("ours", "tq", "stock"):
        out.append(f'<rect x="{lx}" y="122" width="16" height="16" rx="4" fill="{t[s]}"/>')
        out.append(f'<text x="{lx + 24}" y="136" font-size="18" fill="{t["text"]}">{NAMES[s]}</text>')
        lx += 24 + 11 * len(NAMES[s]) + 36
    # recessive grid with one axis, shared by both panels
    top, bottom = 170, y_end - 18
    for v in range(0, VMAX + 1, 200):
        x = bx(v)
        out.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{bottom}" stroke="{t["grid"]}" stroke-width="1"/>')
        out.append(f'<text x="{x:.1f}" y="{bottom + 20}" font-size="14" fill="{t["muted"]}" text-anchor="middle">{v}</text>')
    i = 0
    for it in items:
        if it[0] == "head":
            _, y, title, cond = it
            out.append(f'<text x="48" y="{y}" font-size="21" font-weight="700" fill="{t["text"]}">{title}'
                       f'<tspan font-weight="400" fill="{t["muted"]}">  ·  {cond}</tspan></text>')
        elif it[0] == "label":
            _, y, label = it
            out.append(f'<text x="{X0 - 14}" y="{y + 6:.1f}" font-size="17" fill="{t["text"]}" text-anchor="end">{label}</text>')
        else:
            _, y, s, v, txt, speed = it
            w = bx(v) - X0
            d = i * 0.09
            out.append(f'<path class="bar" style="animation-delay:{d:.2f}s" fill="{t[s]}" '
                       f'd="M{X0},{y} h{w - 4:.1f} a4,4 0 0 1 4,4 v{BAR - 8} a4,4 0 0 1 -4,4 h{-(w - 4):.1f} z"/>')
            weight = "700" if s == "ours" else "400"
            lab = txt + (f'<tspan fill="{t["muted"]}" font-weight="400">  {speed}</tspan>' if speed else "")
            out.append(f'<text class="val" style="animation-delay:{d + 0.9:.2f}s" x="{bx(v) + 8:.1f}" y="{y + 17}" '
                       f'font-size="16" font-weight="{weight}" fill="{t["text"]}">{lab}</text>')
            i += 1
    out.append(f'<text x="48" y="{H - 24}" font-size="16" fill="{t["muted"]}">{FOOT}</text>')
    out.append("</svg>")
    return "\n".join(out)


def font(size, bold=False):
    return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans%s.ttf" % ("-Bold" if bold else ""), size)


def frame(theme, ts, scale=1):
    """One raster frame at time ts seconds, drawn at `scale` and returned at W x H."""
    t = THEMES[theme]
    S = scale
    im = Image.new("RGB", (W * S, H * S), t["bg"])
    d = ImageDraw.Draw(im)
    items, y_end = layout()
    d.text((48 * S, 34 * S), TITLE, font=font(32 * S, True), fill=t["text"])
    d.text((48 * S, 80 * S), SUB, font=font(17 * S), fill=t["muted"])
    lx = 48
    for s in ("ours", "tq", "stock"):
        d.rounded_rectangle([lx * S, 122 * S, (lx + 16) * S, 138 * S], radius=4 * S, fill=t[s])
        d.text(((lx + 24) * S, 119 * S), NAMES[s], font=font(17 * S), fill=t["text"])
        lx += 24 + int(d.textlength(NAMES[s], font=font(17 * S)) / S) + 36
    top, bottom = 170, y_end - 18
    for v in range(0, VMAX + 1, 200):
        x = bx(v)
        d.line([(x * S, top * S), (x * S, bottom * S)], fill=t["grid"], width=S)
        tl = d.textlength(str(v), font=font(13 * S))
        d.text((x * S - tl / 2, (bottom + 6) * S), str(v), font=font(13 * S), fill=t["muted"])
    i = 0
    for it in items:
        if it[0] == "head":
            _, y, title, cond = it
            d.text((48 * S, (y - 20) * S), title, font=font(20 * S, True), fill=t["text"])
            tw = d.textlength(title, font=font(20 * S, True))
            d.text((48 * S + tw, (y - 19) * S), "  ·  " + cond, font=font(18 * S), fill=t["muted"])
        elif it[0] == "label":
            _, y, label = it
            lw = d.textlength(label, font=font(16 * S))
            d.text(((X0 - 14) * S - lw, (y - 10) * S), label, font=font(16 * S), fill=t["text"])
        else:
            _, y, s, v, txt, speed = it
            dly = i * 0.09
            p = min(1.0, max(0.0, (ts - dly) / 1.1))
            p = 1 - (1 - p) ** 3  # ease out
            w = (bx(v) - X0) * p
            if w > 1:
                d.rounded_rectangle([X0 * S, y * S, (X0 + w) * S, (y + BAR) * S], radius=min(4, w / 2) * S, fill=t[s])
                d.rectangle([X0 * S, y * S, (X0 + min(w, 4)) * S, (y + BAR) * S], fill=t[s])
            a = min(1.0, max(0.0, (ts - dly - 0.9) / 0.5))
            if a > 0:
                shown = str(round(v * p)) if p < 1 else txt
                col = blend(t["bg"], t["text"], a)
                f = font(16 * S, s == "ours")
                xx = (X0 + w + 8) * S
                d.text((xx, (y + 2) * S), shown, font=f, fill=col)
                if speed:
                    d.text((xx + d.textlength(shown, font=f), (y + 2) * S), "  " + speed, font=font(16 * S),
                           fill=blend(t["bg"], t["muted"], a))
            i += 1
    d.text((48 * S, (H - 40) * S), FOOT, font=font(15 * S), fill=t["muted"])
    return im.resize((W, H), Image.LANCZOS) if S > 1 else im


def blend(a, b, k):
    ca = [int(a[i:i + 2], 16) for i in (1, 3, 5)]
    cb = [int(b[i:i + 2], 16) for i in (1, 3, 5)]
    return tuple(round(x + (y - x) * k) for x, y in zip(ca, cb))


def main():
    for theme in THEMES:
        with open(os.path.join(HERE, f"speed-{theme}.svg"), "w") as f:
            f.write(svg(theme))
    fps, grow, hold = 25, 2.4, 3.6
    frames = [frame("light", k / fps, scale=2) for k in range(int((grow + hold) * fps))]
    frames[-1].save(os.path.join(HERE, "speed.png"))
    with tempfile.TemporaryDirectory() as tmp:
        for k, im in enumerate(frames):
            im.save(os.path.join(tmp, f"f{k:04d}.png"))
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", os.path.join(tmp, "f%04d.png"),
                        "-vf", "fps=20,split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse=dither=none",
                        "-loop", "0", os.path.join(HERE, "speed.gif")], check=True)
    for n in ("speed-light.svg", "speed-dark.svg", "speed.png", "speed.gif"):
        print(f"{n}: {os.path.getsize(os.path.join(HERE, n)) / 1024:.0f} KiB")


if __name__ == "__main__":
    main()
