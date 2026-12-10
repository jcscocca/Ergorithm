# Draws images/ergorithm-mac-comparison.svg, sized for the README's width (about 830 px on GitHub).
from pathlib import Path
from xml.sax.saxutils import escape

ROWS = [  # name, hardware, note, with drafting (bar, label), without (bar, label)
    ("Ergorithm (this repo)", "2× 256 GB M5 Ultra (64-core) • ~3-bit", "78 tok/s in all for 2 agents", (67.0, "67.0"), (33.0, "33.0")),
    ("bot.dev (FITQ 1.0)", "1× 512 GB M5 Ultra (80-core) • 3.31-bit", "35 tok/s in all for 2 chats", (60.5, "60.5"), (25.1, "25.1")),
    ("drowzeys (4-bit)", "512 GB + 256 GB Macs • 4-bit MXFP4", "", (48.0, "up to 48.0"), (30.0, "30.0")),
    ("BobClawblaw", "2× 512 GB M5 Ultra • 4-bit EXL3", "", (40.0, "33.0–40.0"), (26.0, "26.0")),
    ("drowzeys (3-bit)", "512 GB + 256 GB Macs • ~3-bit TFQ", "", (39.0, "up to 39.0"), (23.0, "23.0")),
    ("Jucee (GGUF)", "256 GB Studio + 128 GB MacBook Pro • 2-bit", "", (33.0, "~33.0 average"), (17.0, "17.0")),
    ("Ciru (CVQ)", "1× 512 GB or 2× 256 GB M5 Ultra • 3.12-bit", "", (28.2, "28.2"), (22.0, "~22.0")),
]
W, TOP, ROW, X0, SCALE = 1000, 132, 84, 370, 6.6
FONT = "-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
INK, MUTED, BLUE, LBLUE, DARK, GREY = "#0F172A", "#475569", "#1D4ED8", "#60A5FA", "#334155", "#94A3B8"

def t(x, y, s, size, fill=INK, weight=400, anchor="start"):
    return (f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{fill}" '
            f'text-anchor="{anchor}">{escape(s)}</text>')

H = TOP + ROW * len(ROWS) + 92
o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="{FONT}">',
     f'<rect width="{W}" height="{H}" fill="#F8FAFC"/>', f'<rect width="{W}" height="6" fill="{BLUE}"/>',
     t(32, 52, "Amazon's Ergo 1.1T on Macs: one request writing code", 28, weight=700),
     t(32, 82, "Tokens a second, as each project reports it (December 9, 2026)", 17, MUTED)]
lx = 32
for color, label in [(BLUE, "Ergorithm, with drafting"), (LBLUE, "Ergorithm, without"), (DARK, "Others, with drafting"), (GREY, "Others, without")]:
    o += [f'<rect x="{lx}" y="98" width="14" height="14" rx="3" fill="{color}"/>', t(lx + 20, 110, label, 15, MUTED)]
    lx += 20 + len(label) * 7.6 + 26
for v in range(0, 81, 20):
    x = X0 + v * SCALE
    o += [f'<line x1="{x}" y1="{TOP - 6}" x2="{x}" y2="{TOP + ROW * len(ROWS)}" stroke="#E2E8F0" stroke-width="1"/>',
          t(x, TOP + ROW * len(ROWS) + 24, str(v), 15, MUTED, anchor="middle")]
o.append(t(X0 + 40 * SCALE, TOP + ROW * len(ROWS) + 48, "tokens a second", 15, MUTED, anchor="middle"))
for i, (name, hw, note, draft, base) in enumerate(ROWS):
    y = TOP + i * ROW
    ours = i == 0
    if ours:
        o.append(f'<rect x="16" y="{y - 4}" width="{W - 32}" height="{ROW - 6}" rx="10" fill="#EFF6FF" stroke="#93C5FD"/>')
    o += [t(32, y + 24, name, 19, BLUE if ours else INK, 700), t(32, y + 46, hw, 14.5, MUTED)]
    if note:
        o.append(t(32, y + 66, note, 14.5, BLUE if ours else MUTED, 700 if ours else 400))
    for (v, label), by, bh, color in [(draft, y + 12, 22, BLUE if ours else DARK), (base, y + 40, 16, LBLUE if ours else GREY)]:
        w = v * SCALE
        o += [f'<rect x="{X0}" y="{by}" width="{w}" height="{bh}" rx="4" fill="{color}"/>',
              t(X0 + w + 10, by + bh / 2 + 6, label, 17 if bh == 22 else 15, BLUE if ours else INK, 700 if bh == 22 else 400)]
o.append(t(32, H - 16, "Ergorithm measured at Ergo's own sampling (temperature 1.0, top-p 0.99). Others' tests and Macs differ.", 14, MUTED))
o.append("</svg>")
Path(__file__).with_name("ergorithm-mac-comparison.svg").write_text("\n".join(o) + "\n")
