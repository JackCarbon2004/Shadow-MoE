"""Draw the recall-to-speed curve (docs/curve.svg) from data/results.json. Standard library only.

Dots are measurements. Dashed lines join dots measured on the SAME host and are interpolations, nothing more.
No line crosses hosts: each host gets its own panel.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(HERE, "..", "data", "results.json"), encoding="utf-8"))

W, H = 860, 450
PW, PH = 330, 260            # plot area of one panel
X0S = (90, 500)              # left edge of each panel's plot area
Y0 = 70                      # top of the plot areas
XMIN, XMAX = 55, 95          # recall@4 on HS20-gate, %
YMIN, YMAX = 0, 27           # more decode tokens/s than demand loading, %

INK, MUTED, GRID = "#1f2328", "#57606a", "#d0d7de"
COLORS = {"token-only-360": "#8c6d1f", "kv-borrow-360": "#0969da", "kv-borrow-512": "#8250df", "oracle": "#1a7f37"}


def sx(x0, v):
    return x0 + (v - XMIN) / (XMAX - XMIN) * PW


def sy(v):
    return Y0 + PH - (v - YMIN) / (YMAX - YMIN) * PH


def panel(x0, title, sub, pts):
    o = [f'<text x="{x0}" y="{Y0 - 34}" font-size="15" font-weight="600" fill="{INK}">{title}</text>',
         f'<text x="{x0}" y="{Y0 - 16}" font-size="12" fill="{MUTED}">{sub}</text>']
    for v in range(YMIN, YMAX + 1, 5):
        y = sy(v)
        o.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x0 + PW}" y2="{y:.1f}" stroke="{GRID}" stroke-width="1"/>')
        o.append(f'<text x="{x0 - 8}" y="{y + 4:.1f}" font-size="11" text-anchor="end" fill="{MUTED}">{v}%</text>')
    for v in range(XMIN, XMAX + 1, 10):
        x = sx(x0, v)
        o.append(f'<line x1="{x:.1f}" y1="{Y0 + PH}" x2="{x:.1f}" y2="{Y0 + PH + 4}" stroke="{MUTED}"/>')
        o.append(f'<text x="{x:.1f}" y="{Y0 + PH + 18}" font-size="11" text-anchor="middle" fill="{MUTED}">{v}</text>')
    o.append(f'<line x1="{x0}" y1="{Y0 + PH}" x2="{x0 + PW}" y2="{Y0 + PH}" stroke="{MUTED}"/>')
    pts = sorted(pts, key=lambda p: p[0])
    path = " ".join(f"{'M' if i == 0 else 'L'}{sx(x0, p[0]):.1f},{sy(p[1]):.1f}" for i, p in enumerate(pts))
    o.append(f'<path d="{path}" fill="none" stroke="{MUTED}" stroke-width="1.5" stroke-dasharray="5,4"/>')
    for x, y, label, key, anchor, dx, dy in pts:
        cx, cy = sx(x0, x), sy(y)
        o.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5.5" fill="{COLORS[key]}"/>')
        o.append(f'<text x="{cx + dx:.1f}" y="{cy + dy:.1f}" font-size="11.5" text-anchor="{anchor}" fill="{INK}">'
                 f'{label}</text>')
    return o


m = {x["id"]: x for x in D["models"]}
A, B = D["hosts"]["A"], D["hosts"]["B"]
orx = D["oracle_recall_hs20"]
b360 = D["host_B_kv_borrow_360"]
pa = [(m["token-only-360"]["recall_hs20"], m["token-only-360"]["tokps_pct"], f'token-only +{m["token-only-360"]["tokps_pct"]:.2f}%',
       "token-only-360", "start", 8, 20),
      (m["kv-borrow-360"]["recall_hs20"], m["kv-borrow-360"]["tokps_pct"], f'KV-borrow 360 +{m["kv-borrow-360"]["tokps_pct"]:.2f}%',
       "kv-borrow-360", "start", 10, 4),
      (orx, A["oracle_pump_tokps_pct"], f'perfect predictor +{A["oracle_pump_tokps_pct"]:.1f}%', "oracle", "end", -8, -10)]
pb = [(m["kv-borrow-360"]["recall_hs20"], b360["tokps_pct"], f'KV-borrow 360 +{b360["tokps_pct"]:.2f}%',
       "kv-borrow-360", "start", 4, 22),
      (m["kv-borrow-512"]["recall_hs20"], m["kv-borrow-512"]["tokps_pct"], f'KV-borrow 512 +{m["kv-borrow-512"]["tokps_pct"]:.2f}%',
       "kv-borrow-512", "start", 10, 0),
      (orx, B["oracle_pump_tokps_pct"], f'perfect predictor +{B["oracle_pump_tokps_pct"]:.1f}%', "oracle", "end", -8, -10)]

s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
     f'font-family="-apple-system, Segoe UI, Helvetica, Arial, sans-serif" role="img" '
     f'aria-label="Drop 1, superseded: recall to speed, two hosts, separate panels, both arms at 20%, not equal VRAM">',
     f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
     f'<text x="{W - 12}" y="16" font-size="11" font-weight="600" text-anchor="end" fill="#cf222e">'
     f'Drop 1 (superseded): GPU shadows, both arms at 20% resident, NOT equal VRAM</text>']
s += panel(X0S[0], "Host A (E2)", f'demand {A["demand_ms"]:.3f} ms/token', pa)
s += panel(X0S[1], "Host B (E3), not comparable with A", f'demand {B["demand_ms"]:.3f} ms/token', pb)
s.append(f'<text x="{(X0S[0] + X0S[1] + PW) / 2:.0f}" y="{Y0 + PH + 42}" font-size="12" text-anchor="middle" fill="{INK}">'
         f'recall@4 of the live hints on HS20-gate (%, against the reference router)</text>')
s.append(f'<text transform="translate(26,{Y0 + PH / 2:.0f}) rotate(-90)" font-size="12" text-anchor="middle" fill="{INK}">'
         f'more decode tokens/s than demand loading (%)</text>')
for i, t in enumerate(("Dots: measured (shadows: mean of 3 pairs; perfect predictor: 1 run, against demand repeat 1).",
                       "Dashed lines: interpolation within one host, not measurements.",
                       f"Perfect predictor = replay of the engine's own routes; they agree with the reference router at {orx:.2f}%",
                       "on HS20-gate, hence its x position.")):
    s.append(f'<text x="{X0S[0]}" y="{H - 62 + 15 * i}" font-size="11" fill="{MUTED}">{t}</text>')
s.append("</svg>")
open(os.path.join(HERE, "curve.svg"), "w", encoding="utf-8", newline="\n").write("\n".join(s) + "\n")
print("wrote docs/curve.svg")
