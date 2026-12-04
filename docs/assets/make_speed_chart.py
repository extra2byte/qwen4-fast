#!/usr/bin/env python3
"""Draw the speed chart of the README and of posts: animated SVG (light, dark), PNG and GIF.

    docker run --rm -v "$PWD:/r" -w /r --entrypoint python3 vllm/vllm-openai:qwen4 docs/assets/make_speed_chart.py

Needs Pillow and ffmpeg (both in the vLLM image). Every number comes from a results/ folder named below.
The SVG and the GIF follow one timeline (TL): text slides in, bars grow one after another, the speed-ups
pop in, everything holds, then the loop starts again.
"""
import os
import subprocess
import tempfile

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
W, H = 1200, 675

# (group label, [(series, value, shown text)]); series: ours | stock
GROUPS = [  # results/stock-fp8-mtp3-ctx32k, results/i03-dflash2-all-full
    ("1 user, sampling", [("stock", 140, "140"), ("ours", 313, "313")]),
    ("1 user, greedy", [("stock", 153, "153"), ("ours", 336, "336")]),
    ("8 users", [("stock", 270, "270"), ("ours", 815, "815")]),
]
NAMES = {"ours": "qwen4-fast", "stock": "stock vLLM"}
THEMES = {  # validated with the dataviz palette checker (categorical slots 1 and 3, light and dark steps)
    "light": {"bg": "#ffffff", "text": "#191919", "muted": "#666666", "grid": "#e6e6e6",
              "ours": "#257de0", "stock": "#00b894"},
    "dark": {"bg": "#191919", "text": "#efefef", "muted": "#9c9c9c", "grid": "#333333",
             "ours": "#338ced", "stock": "#00a888"},
}
X0, X1, VMAX = 250, 1090, 900          # bar start, bar end at VMAX tok/s
BAR, INNER, GAP = 36, 6, 34
TITLE = "Qwen4-35B-A3B on one RTX 6000 Ada"
SUB = "Decode tok/s, higher is better. Same card, same 8 prompts, 1,024 tokens each."
HEAD, COND = "vs stock vLLM", "thinking on  ·  8 users: end-to-end sum"
FOOT = "github.com/extra2byte/qwen4-fast  ·  raw log for every number"

# Timeline in seconds: when each element starts; how long it takes to come in; the loop length.
CYCLE, IN_TEXT, IN_BAR, IN_POP, OUT = 9.0, 0.55, 1.0, 0.4, 0.6
TL = {"title": 0.0, "sub": 0.2, "legend": 0.4, "axis": 0.55, "head": 0.7, "foot": 3.4}
def t_group(g): return 1.0 + 0.55 * g          # group label and its first bar
def t_bar(g, k): return t_group(g) + 0.18 * k  # k-th bar in the group


def rows():
    """(kind, y, ...) for labels and bars; shared by the SVG and the raster frames."""
    out, y = [], 236
    for g, (label, bars) in enumerate(GROUPS):
        base = next(v for s, v, _ in bars if s != "ours")
        out.append(("label", y + (len(bars) * (BAR + INNER) - INNER) / 2, g, label))
        for k, (s, v, txt) in enumerate(bars):
            out.append(("bar", y, g, k, s, v, txt, f"{v / base:.1f}×" if s == "ours" else ""))
            y += BAR + INNER
        y += GAP - INNER
    return out, y


def bx(v):
    return X0 + (X1 - X0) * v / VMAX


# ---------------------------------------------------------------- SVG
def pct(sec):
    return f"{100 * sec / CYCLE:.2f}%"


def svg(theme):
    t = THEMES[theme]
    rs, y_end = rows()
    hold = pct(CYCLE - OUT)
    ease = "animation-timing-function:cubic-bezier(.2,.8,.2,1)"
    css = [
        "text{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif}",
        ".a{animation-duration:%gs;animation-iteration-count:infinite;animation-fill-mode:both}" % CYCLE,
        ".up{animation-name:up}.fade{animation-name:fade}.pop{animation-name:pop;transform-box:fill-box;transform-origin:left center}",
        ".grow{animation-name:grow;transform-box:fill-box;transform-origin:left center}",
        f"@keyframes up{{0%{{opacity:0;transform:translateY(16px);{ease}}}{pct(IN_TEXT)}{{opacity:1;transform:none}}"
        f"{hold}{{opacity:1;transform:none}}100%{{opacity:0;transform:none}}}}",
        f"@keyframes fade{{0%{{opacity:0}}{pct(IN_TEXT)}{{opacity:1}}{hold}{{opacity:1}}100%{{opacity:0}}}}",
        f"@keyframes grow{{0%{{transform:scaleX(0);{ease}}}{pct(IN_BAR)}{{transform:scaleX(1)}}"
        f"{hold}{{transform:scaleX(1);opacity:1}}100%{{transform:scaleX(1);opacity:0}}}}",
        f"@keyframes pop{{0%{{opacity:0;transform:scale(.3)}}{pct(IN_POP * 0.6)}{{opacity:1;transform:scale(1.18)}}"
        f"{pct(IN_POP)}{{transform:scale(1)}}{hold}{{opacity:1;transform:scale(1)}}100%{{opacity:0;transform:scale(1)}}}}",
        "@media (prefers-reduced-motion:reduce){.a{animation:none}}",
    ]

    def a(cls, start):
        return f'class="a {cls}" style="animation-delay:{start:.2f}s"'

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" '
           f'aria-label="{TITLE}: qwen4-fast against stock vLLM">',
           "<style>" + "".join(css) + "</style>",
           f'<rect width="{W}" height="{H}" fill="{t["bg"]}"/>',
           f'<text {a("up", TL["title"])} x="48" y="62" font-size="34" font-weight="700" fill="{t["text"]}">{TITLE}</text>',
           f'<text {a("up", TL["sub"])} x="48" y="96" font-size="19" fill="{t["muted"]}">{SUB}</text>',
           f'<g {a("up", TL["legend"])}>']
    lx = 48
    for s in ("ours", "stock"):
        out.append(f'<rect x="{lx}" y="122" width="16" height="16" rx="4" fill="{t[s]}"/>')
        out.append(f'<text x="{lx + 24}" y="136" font-size="18" fill="{t["text"]}">{NAMES[s]}</text>')
        lx += 24 + 11 * len(NAMES[s]) + 36
    out.append("</g>")
    out.append(f'<text {a("up", TL["head"])} x="48" y="196" font-size="21" font-weight="700" fill="{t["text"]}">{HEAD}'
               f'<tspan font-weight="400" fill="{t["muted"]}">  ·  {COND}</tspan></text>')
    top, bottom = 214, y_end - 10
    out.append(f'<g {a("fade", TL["axis"])}>')
    for v in range(0, VMAX + 1, 200):
        x = bx(v)
        out.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{bottom}" stroke="{t["grid"]}" stroke-width="1"/>')
        out.append(f'<text x="{x:.1f}" y="{bottom + 20}" font-size="14" fill="{t["muted"]}" text-anchor="middle">{v}</text>')
    out.append("</g>")
    for r in rs:
        if r[0] == "label":
            _, y, g, label = r
            out.append(f'<text {a("up", t_group(g))} x="{X0 - 14}" y="{y + 6:.1f}" font-size="17" fill="{t["text"]}" '
                       f'text-anchor="end">{label}</text>')
            continue
        _, y, g, k, s, v, txt, speed = r
        st, w = t_bar(g, k), bx(v) - X0
        out.append(f'<path {a("grow", st)} fill="{t[s]}" '
                   f'd="M{X0},{y} h{w - 4:.1f} a4,4 0 0 1 4,4 v{BAR - 8} a4,4 0 0 1 -4,4 h{-(w - 4):.1f} z"/>')
        bold = ' font-weight="700"' if s == "ours" else ""
        out.append(f'<text {a("up", st + IN_BAR * 0.7)} x="{bx(v) + 10:.1f}" y="{y + 24}" font-size="18"{bold} '
                   f'fill="{t["text"]}">{txt}</text>')
        if speed:
            out.append(f'<text {a("pop", st + IN_BAR)} x="{bx(v) + 10 + 11 * len(txt) + 14:.1f}" y="{y + 24}" '
                       f'font-size="18" font-weight="700" fill="{t["muted"]}">{speed}</text>')
    out.append(f'<text {a("fade", TL["foot"])} x="48" y="{H - 24}" font-size="16" fill="{t["muted"]}">{FOOT}</text>')
    out.append("</svg>")
    return "\n".join(out)


# ---------------------------------------------------------------- raster (GIF, PNG)
def font(size, bold=False):
    return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans%s.ttf" % ("-Bold" if bold else ""), size)


def ease(p):
    p = min(1.0, max(0.0, p))
    return 1 - (1 - p) ** 3


def alpha_at(ts, start, dur):
    """Visibility of an element: comes in over dur from start, leaves in the last OUT seconds of its cycle."""
    if ts < start:
        return 0.0
    loc = ts - start
    if loc > CYCLE - OUT:
        return max(0.0, 1 - (loc - (CYCLE - OUT)) / OUT)
    return ease(loc / dur)


def blend(a, b, k):
    ca = [int(a[i:i + 2], 16) for i in (1, 3, 5)]
    cb = [int(b[i:i + 2], 16) for i in (1, 3, 5)]
    return tuple(round(x + (y - x) * k) for x, y in zip(ca, cb))


def frame(theme, ts, S=2):
    """The chart at time ts (seconds into the loop), drawn at S x and returned at W x H."""
    t = THEMES[theme]
    im = Image.new("RGB", (W * S, H * S), t["bg"])
    d = ImageDraw.Draw(im)
    rs, y_end = rows()

    def text(x, y, s, size, colour, start, bold=False, slide=16, dur=IN_TEXT):
        k = alpha_at(ts, start, dur)
        if k > 0:
            dy = slide * (1 - k) if ts - start < dur else 0
            d.text((x * S, (y + dy) * S), s, font=font(size * S, bold), fill=blend(t["bg"], t[colour], k))
        return k

    text(48, 34, TITLE, 32, "text", TL["title"], True)
    text(48, 80, SUB, 17, "muted", TL["sub"])
    k = alpha_at(ts, TL["legend"], IN_TEXT)
    lx = 48
    for s in ("ours", "stock"):
        if k > 0:
            dy = 16 * (1 - k) if ts - TL["legend"] < IN_TEXT else 0
            d.rounded_rectangle([lx * S, (122 + dy) * S, (lx + 16) * S, (138 + dy) * S], radius=4 * S,
                                fill=blend(t["bg"], t[s], k))
            d.text(((lx + 24) * S, (119 + dy) * S), NAMES[s], font=font(17 * S), fill=blend(t["bg"], t["text"], k))
        lx += 24 + int(d.textlength(NAMES[s], font=font(17 * S)) / S) + 36
    kh = text(48, 176, HEAD, 20, "text", TL["head"], True)
    if kh > 0:
        hw = d.textlength(HEAD, font=font(20 * S, True)) / S
        text(48 + hw, 177, "  ·  " + COND, 18, "muted", TL["head"])
    top, bottom = 214, y_end - 10
    ka = alpha_at(ts, TL["axis"], IN_TEXT)
    if ka > 0:
        for v in range(0, VMAX + 1, 200):
            x = bx(v)
            d.line([(x * S, top * S), (x * S, bottom * S)], fill=blend(t["bg"], t["grid"], ka), width=S)
            tl = d.textlength(str(v), font=font(13 * S)) / S
            d.text(((x - tl / 2) * S, (bottom + 6) * S), str(v), font=font(13 * S), fill=blend(t["bg"], t["muted"], ka))
    for r in rs:
        if r[0] == "label":
            _, y, g, label = r
            lw = d.textlength(label, font=font(16 * S)) / S
            text(X0 - 14 - lw, y - 10, label, 16, "text", t_group(g))
            continue
        _, y, g, k_, s, v, txt, speed = r
        st = t_bar(g, k_)
        loc = ts - st
        if loc < 0:
            continue
        p = ease(loc / IN_BAR)
        fade = 1.0 if loc <= CYCLE - OUT else max(0.0, 1 - (loc - (CYCLE - OUT)) / OUT)
        w = (bx(v) - X0) * p
        col = blend(t["bg"], t[s], fade)
        if w > 1:
            d.rounded_rectangle([X0 * S, y * S, (X0 + w) * S, (y + BAR) * S], radius=min(4, w / 2) * S, fill=col)
            d.rectangle([X0 * S, y * S, (X0 + min(w, 4)) * S, (y + BAR) * S], fill=col)
        if loc > IN_BAR * 0.15:  # the number counts up with the bar
            shown = txt if p >= 0.999 else str(round(v * p))
            f = font(17 * S, s == "ours")
            kv = min(1.0, (loc - IN_BAR * 0.15) / 0.3) * fade
            d.text(((X0 + w + 10) * S, (y + 8) * S), shown, font=f, fill=blend(t["bg"], t["text"], kv))
            if speed and loc > IN_BAR:
                q = (loc - IN_BAR) / IN_POP
                sc = 0.3 + 0.88 * min(1.0, q / 0.6) if q < 0.6 else (1.18 - 0.18 * min(1.0, (q - 0.6) / 0.4))
                fs = max(1, round(17 * sc))
                tw = d.textlength(txt, font=f) / S
                kp = min(1.0, q / 0.6) * fade
                d.text(((bx(v) + 10 + tw + 14) * S, (y + 8 + (17 - fs) / 2) * S), speed, font=font(fs * S, True),
                       fill=blend(t["bg"], t["muted"], kp))
    text(48, H - 40, FOOT, 15, "muted", TL["foot"], slide=0)
    return im.resize((W, H), Image.LANCZOS)


def main():
    for theme in THEMES:
        with open(os.path.join(HERE, f"speed-{theme}.svg"), "w") as f:
            f.write(svg(theme))
    fps = 20
    frames = [frame("light", k / fps) for k in range(int(CYCLE * fps))]
    frame("light", CYCLE - OUT - 0.01).save(os.path.join(HERE, "speed.png"))
    with tempfile.TemporaryDirectory() as tmp:
        for k, im in enumerate(frames):
            im.save(os.path.join(tmp, f"f{k:04d}.png"))
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", os.path.join(tmp, "f%04d.png"),
                        "-vf", "split[a][b];[a]palettegen=max_colors=96[p];[b][p]paletteuse=dither=none",
                        "-loop", "0", os.path.join(HERE, "speed.gif")], check=True)
        frames[int(1.6 * fps)].save(os.path.join(HERE, ".mid.png"))
    for n in ("speed-light.svg", "speed-dark.svg", "speed.png", "speed.gif"):
        print(f"{n}: {os.path.getsize(os.path.join(HERE, n)) / 1024:.0f} KiB")


if __name__ == "__main__":
    main()
