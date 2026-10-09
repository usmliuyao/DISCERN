"""Figure 3 (the DISCERN framework, Section 4), drawn as SVG and converted to PDF.
The ranks shown in part 2 are those of Example 1 in the first training run.
Canvas 1100 px wide (1 px = 0.448 pt at 174 mm); smallest text 18 px (8.1 pt); subscripts 15 px.
Run from figures/: python3 build_fig3_svg.py -> Fig3.svg/.pdf/_preview.png"""
from svglib import *

W, H = 1100, 766
F = MIN_FONT
MATH = "Times New Roman"
C.update(dict(ret="#8c96a3", ret_bg="#f4f6f8", ret_dark="#44546a", coral_bg="#fdf1ea", coral_dk="#c0492b",
              blue_bg="#eaf2fb", yel="#fff4d0", yel_edge="#e0bd57", pblue="#dfeaf8", pblue_edge="#8fb0d9",
              vec="#a9b3bf", tok="#fff3df", red_up="#e2483a", rel_bg="#e8f5ec"))

add(f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape" '
    f'width="{W}" height="{H}" viewBox="0 0 {W} {H}">')
marker_defs([C["text"], C["red_up"], C["ret_dark"]])
rect(0, 0, W, H, "white", r=0)


# ---------------------------------------------------------------- helpers
def doc(x, y, s=1.0, edge=None):
    """judgment document with a red court seal"""
    w, h, f = 22 * s, 28 * s, 7 * s
    e = edge or C["ret_dark"]
    add(f'<g class="doc"><path d="M{x:.1f},{y:.1f} h{w-f:.1f} l{f:.1f},{f:.1f} v{h-f:.1f} h{-w:.1f} z" fill="white" stroke="{e}" stroke-width="{1.4*s:.2f}" stroke-linejoin="round"/>'
        f'<path d="M{x+w-f:.1f},{y:.1f} v{f:.1f} h{f:.1f}" fill="#e3e7ec" stroke="{e}" stroke-width="{1.1*s:.2f}"/>')
    for i in range(4):
        x2 = x + (w - 5 * s if i < 3 else 11 * s)
        add(f'<line x1="{x+4*s:.1f}" y1="{y+(9+i*4)*s:.1f}" x2="{x2:.1f}" y2="{y+(9+i*4)*s:.1f}" stroke="#9aa5b2" stroke-width="{1.1*s:.2f}"/>')
    add(f'<circle cx="{x+w-5*s:.1f}" cy="{y+h-6*s:.1f}" r="{4*s:.1f}" fill="#e05a47" stroke="white" stroke-width="{0.8*s:.2f}"/></g>')


def arr(points, col=None, sw=2.2, bridge=False):
    col = col or C["text"]
    d = "M" + " L".join(f"{x},{y}" for x, y in points)
    if bridge:
        add(f'<path d="{d}" fill="none" stroke="white" stroke-width="{sw + 8}" stroke-linejoin="round"/>')
    add(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="{sw}" stroke-linejoin="round" marker-end="url(#ah-{col[1:]})"/>')


def line(points, col, sw=1.6):
    d = "M" + " L".join(f"{x},{y}" for x, y in points)
    add(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="{sw}" stroke-linejoin="round"/>')


def lab(x, y, s, col=None, anchor="start", bold=False, bg="white"):
    w = tw(s, F) * (1.07 if bold else 1)
    x0 = x - (w / 2 if anchor == "middle" else (w if anchor == "end" else 0))
    if bg:
        rect(x0 - 3, y - F + 1, w + 6, F + 6, bg, r=3)
    text(x, y, s, F, col, bold=bold, anchor=anchor)


_tf = {}
def _tw(s, size, italic):
    from PIL import ImageFont
    k = (size, italic)
    if k not in _tf:
        _tf[k] = ImageFont.truetype("/System/Library/Fonts/Supplemental/Times New Roman" + (" Italic" if italic else "") + ".ttf", size)
    return _tf[k].getlength(s)


def math(x, y, parts, size=20, col=None, anchor="start"):
    """maths as separate text runs (cairosvg mishandles tspans): parts = [(text, 'n' italic | 'up' upright | 'sub')]"""
    col = col or C["text"]
    runs = []
    for t, k in parts:
        sz = 15 if k == "sub" else size
        it = k != "up" and not (k == "sub" and not t.isalpha())
        if k == "sub":
            it = False
        runs.append((t, sz, it, 5 if k == "sub" else 0, _tw(t, sz, it)))
    total = sum(r[4] for r in runs)
    cx = x - (total / 2 if anchor == "middle" else (total if anchor == "end" else 0))
    for t, sz, it, dy, w in runs:
        fs = ' font-style="italic"' if it else ""
        add(f'<text x="{cx:.1f}" y="{y + dy:.1f}" font-family="{MATH}" font-size="{sz}" fill="{col}"{fs} xml:space="preserve">{esc(t)}</text>')
        cx += w
    return total


def chip(x, y, s, fill, edge, w=None, h=30, col=None, bold=False, sw=1.3):
    w = w or tw(s, F) * (1.07 if bold else 1) + 16
    assert tw(s, F) * (1.07 if bold else 1) <= w - 4, (s, w)
    rect(x, y, w, h, fill, edge, sw, 6)
    text(x + w / 2, y + h / 2 + 6.5, s, F, col, bold=bold, anchor="middle")
    return x + w


def block(x, y, w, s, kind, h=28):
    fill, edge = (C["yel"], C["yel_edge"]) if kind == "y" else (C["pblue"], C["pblue_edge"])
    assert tw(s, F) <= w - 8, (s, w)
    rect(x, y, w, h, fill, edge, 1.3, 6)
    text(x + w / 2, y + h / 2 + 6.5, s, F, anchor="middle")


def badge(cx, cy, n, col, r=13, solid=True):
    add(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{col if solid else "white"}" stroke="{col}" stroke-width="2"/>')
    text(cx, cy + 6.5, str(n), F, "white" if solid else col, bold=True, anchor="middle")


def vecs(x, y, n=4, s=15, gap=3, col=None):
    for i in range(n):
        rect(x + i * (s + gap), y, s, s, col or C["vec"], "#8692a0", 0.8, 3)
    return x + n * (s + gap)


def leaf(x, y, num, rel=False, w=46, h=58):
    """case card with a document icon above the case number"""
    rect(x, y, w, h, C["rel_bg"] if rel else "white", C["green"] if rel else "#aab3bd", 1.8 if rel else 1.2, 6)
    doc(x + w / 2 - 10, y + 5, 0.9, C["green"] if rel else None)
    text(x + w / 2, y + h - 8, num, F, C["green"] if rel else None, bold=rel, anchor="middle")
    return x + w


def section_title(x, y, n, s, col, solid=True):
    badge(x + 14, y - 7, n, col, solid=solid)
    text(x + 34, y, s, 21, col, bold=True)


# ================= frame, title =================
rect(4, 8, W - 8, H - 12, "white", C["ret_dark"], 2.0, 14)
text(18, 44, "DISCERN", 34, C["ret_dark"], bold=True)

# ================= A. Example 1 (x 14..236) =================
group("example")
rect(14, 60, 222, 548, "#fbfcfd", "#c9cfd6", 1.4, 12)
text(26, 86, "Example 1", 21, bold=True)
rect(22, 96, 206, 154, C["amber_bg"], C["amber"], 1.8, 10)
text(32, 118, "Query case", F, "#a8691a", bold=True)
doc(200, 101, 0.95, C["amber"])
for i, l in enumerate(["shell companies", "registered; business", "licences and bank", "accounts sold"]):
    assert tw(l, F) <= 196, l
    text(30, 141 + i * 20, l, F)
x = 30
for t in ["t1", "t2", "t3", "…", "tn"]:
    if t == "…":
        text(x + 9, 240, "…", F, anchor="middle"); x += 18; continue
    rect(x, 218, 32, 26, "#ffe7bd", C["amber"], 1.2, 5)
    math(x + 16, 237, [(t[0], "n"), (t[1:], "sub")], 18, anchor="middle"); x += 36
cards = [("case 1755", ["sold licences and", "accounts of three", "companies"], True),
         ("case 1741", ["bought four forged", "tour-guide certificates"], False),
         ("case 1775", ["forged property", "certificates for a", "bathhouse"], False)]
y = 258
for n, ls, rel in cards:
    h = 34 + 20 * len(ls)
    rect(22, y, 206, h, C["rel_bg"] if rel else "white", C["green"] if rel else "#b9c0c8", 2 if rel else 1.2, 8)
    doc(30, y + 6, 0.85, C["green"] if rel else None)
    text(56, y + 22, n, F, C["green"] if rel else None, bold=True)
    for j, l in enumerate(ls):
        assert tw(l, F) <= 196, l
        text(30, y + 44 + j * 20, l, F)
    y += h + 6
CARD_TOP, CARD_BOT = 258, y - 6
rect(22, 540, 206, 62, C["amber_bg"], C["amber"], 1.8, 10)
icon("tag", 28, 546, 22, C["amber"])
text(56, 564, "relevance labels", F, bold=True)
text(30, 590, "1755, 1805, 1772", F, C["green"], bold=True)
end()

# ================= B. generative retrieval model (x 264..706, y 104..560) =================
MX0, MX1, MY0, MY1 = 264, 706, 104, 560
group("model")
rect(MX0, MY0, MX1 - MX0, MY1 - MY0, C["ret_bg"], C["ret"], 2, 14)
text(MX0 + 14, MY1 - 8, "generative retrieval model", F, C["ret_dark"], bold=True)
# encoder
EX0, EX1, EY0, EY1 = 276, 446, 116, 344
rect(EX0, EY0, EX1 - EX0, EY1 - EY0, "white", C["ret"], 1.4, 10)
math((EX0 + EX1) / 2, EY0 + 22, [("Encoder × ", "up"), ("N", "n")], 19, C["ret_dark"], anchor="middle")
text(EX0 + 10, EY0 + 46, "query states", F, C["sub"])
qx = vecs(EX0 + 12, EY0 + 54, 3) + 2
text(qx + 8, EY0 + 67, "…", F, anchor="middle")
vecs(qx + 18, EY0 + 54, 2)
text(EX0 + 10, EY0 + 98, "mean-pool", F, C["sub"])
arr([(EX0 + 98, EY0 + 92), (EX0 + 106, EY0 + 92)], C["text"], 1.6)
rect(EX0 + 106, EY0 + 76, 58, 26, "#ffd890", C["amber"], 1.4, 6)
math(EX0 + 135, EY0 + 95, [("enc(", "up"), ("q", "n"), (")", "up")], 18, anchor="middle")
for j, (s, k) in enumerate([("Add & Norm", "y"), ("Feed Forward", "b"), ("Add & Norm", "y"), ("Self-Attention", "b")]):
    block(EX0 + 12, EY0 + 110 + j * 28, EX1 - EX0 - 24, s, k, h=25)
# table E
TX0, TX1, TY0, TY1 = 276, 446, 356, 532
rect(TX0, TY0, TX1 - TX0, TY1 - TY0, "white", C["ret"], 1.3, 8)
math(TX0 + 12, TY0 + 22, [("E", "n")], 20)
text(TX0 + 30, TY0 + 20, "case texts,", F, C["sub"])
text(TX0 + 30, TY0 + 40, "same encoder", F, C["sub"])
for i, n in enumerate(["1755", "1741", "1775", "1805", "1772"]):
    y = TY0 + 50 + i * 24
    math(TX0 + 12, y + 16, [("E", "n"), ("[" + n + "]", "up")], 17)
    vecs(TX0 + 82, y + 3, 3, 14, 3)
    text(TX0 + 146, y + 15, "…", F, anchor="middle")
arr([(330, EY1), (330, TY0)], C["ret_dark"], 1.8)
# decoder
DX0, DX1, DY0, DY1 = 516, 700, 116, 344
rect(DX0, DY0, DX1 - DX0, DY1 - DY0, "white", C["ret"], 1.4, 10)
math((DX0 + DX1) / 2, DY0 + 22, [("Decoder × ", "up"), ("N", "n")], 19, C["ret_dark"], anchor="middle")
text((DX0 + DX1) / 2, DY0 + 46, "generated output", F, C["sub"], anchor="middle")
x = DX0 + 5
x = chip(x, DY0 + 54, "Art. 280(1)", C["tok"], C["amber"], w=90) + 2
x = chip(x, DY0 + 54, "case", C["tok"], C["amber"], w=44) + 2
x = chip(x, DY0 + 54, "end", "#eef0f3", C["ret"], w=36)
assert x <= DX1 - 4, x
arr([((DX0 + DX1) / 2, DY0 + 112), ((DX0 + DX1) / 2, DY0 + 86)], C["ret_dark"], 1.4)
for j, (s, k) in enumerate([("Feed Forward", "b"), ("Cross-Attention", "y"), ("Masked Self-Att.", "b")]):
    block(DX0 + 12, DY0 + 114 + j * 36, DX1 - DX0 - 24, s, k, h=28)
arr([(EX1, EY0 + 62), (511, EY0 + 62), (511, DY0 + 164), (DX0 + 12, DY0 + 164)], C["text"], 2)
lab(462, 236, "query", bg=None); lab(462, 256, "states", bg=None)
# prefix tree
PX0, PX1, PY0, PY1 = 516, 700, 356, 532
rect(PX0, PY0, PX1 - PX0, PY1 - PY0, "white", C["ret"], 1.3, 8)
text(PX0 + 10, PY0 + 22, "Prefix tree", F, C["ret_dark"], bold=True)
icon("scales", PX0 + 8, PY0 + 32, 26, C["amber"])
chip(PX0 + 38, PY0 + 32, "Art. 280(1)", C["amber_bg"], C["amber"], w=96)
chip(PX0 + 136, PY0 + 32, "other", "#f2f4f6", "#c7cdd4", w=46, col="#9aa5b2")
text(PX1 - 8, PY0 + 22, "siblings", 16, "#9aa5b2", anchor="end", italic=True)
xs = [PX0 + 12, PX0 + 62, PX0 + 136]
for xi in xs:
    line([(PX0 + 86, PY0 + 62), (PX0 + 86, PY0 + 72), (xi + 23, PY0 + 72), (xi + 23, PY0 + 80)], C["ret_dark"], 1.3)
leaf(xs[0], PY0 + 80, "1775"); leaf(xs[1], PY0 + 80, "1741")
text(PX0 + 124, PY0 + 114, "…", F, anchor="middle")
leaf(xs[2], PY0 + 80, "1755", rel=True)
arr([(608, DY1), (608, PY0)], C["ret_dark"], 1.6)
# inputs from Example 1
arr([(228, 231), (244, 231), (244, EY0 + 196), (EX0, EY0 + 196)], C["text"], 2)
line([(228, 300), (252, 300), (252, 500), (228, 500)], C["text"], 1.8)
line([(228, 400), (252, 400)], C["text"], 1.8)
arr([(252, 400), (260, 400), (260, EY0 + 214), (EX0, EY0 + 214)], C["text"], 2)
end()

# ================= C2. two-level score (right column, top) =================
SX0, SX1, SY0, SY1 = 722, 1088, 104, 370
group("score")
rect(SX0, SY0, SX1 - SX0, SY1 - SY0, C["blue_bg"], C["blue"], 2, 14)
section_title(SX0 + 14, SY0 + 32, 2, "Two-level score", C["blue"])
rect(SX0 + 14, SY0 + 46, SX1 - SX0 - 28, 38, "#fff8e6", "#e8c77a", 1.3, 8)
math((SX0 + SX1) / 2, SY0 + 72, [("g", "n"), (" = cos(enc(", "up"), ("q", "n"), ("), ", "up"), ("E", "n"), ("[", "up"),
                                 ("c", "n"), ("]) / ", "up"), ("τ", "n")], 21, anchor="middle")
rect(SX0 + 14, SY0 + 92, SX1 - SX0 - 28, 38, "#fff8e6", "#e8c77a", 1.3, 8)
math((SX0 + SX1) / 2, SY0 + 118, [("s", "n"), (" = ", "up"), ("s", "n"), ("ID", "sub"), (" + ", "up"), ("w", "n"),
                                  (" · ", "up"), ("g", "n")], 21, anchor="middle")
# real ranks of Example 1 (first training run; Fig. 1)
tx0, ty0 = SX0 + 14, SY0 + 142
cw = [92, 130, 116]
rect(tx0, ty0, sum(cw), 28, "white", "#b7c9e2", 1, 0)
text(tx0 + 8, ty0 + 20, "rank by", F, C["blue"], bold=True)
math(tx0 + cw[0] + cw[1] / 2, ty0 + 21, [("s", "n"), ("ID", "sub"), (" alone", "up")], 19, C["blue"], anchor="middle")
math(tx0 + cw[0] + cw[1] + cw[2] / 2, ty0 + 21, [("s", "n")], 20, C["blue"], anchor="middle")
for i, (n, a, b) in enumerate([("1775", "1", "13"), ("1741", "2", "4"), ("1755", "8", "1")]):
    y = ty0 + 28 + i * 30
    rel = n == "1755"
    cx = tx0
    for k, w in enumerate(cw):
        rect(cx, y, w, 30, C["rel_bg"] if (rel and k == 0) else "white", "#b7c9e2", 1, 0)
        cx += w
    text(tx0 + cw[0] / 2, y + 21, n, F, C["green"] if rel else None, bold=True, anchor="middle")
    text(tx0 + cw[0] + cw[1] / 2, y + 21, a, F, anchor="middle")
    text(tx0 + cw[0] + cw[1] + cw[2] / 2, y + 21, b, F, C["blue"] if rel else None, bold=rel, anchor="middle")
assert sum(cw) <= SX1 - SX0 - 28
end()
# inputs of (2)
arr([(EX0 + 154, EY0 + 76), (EX0 + 154, 78), (1066, 78), (1066, SY0 + 46)], C["text"], 2)
lab(600, 84, "enc(q)", anchor="middle")
arr([(TX1, TY0 + 30), (455, TY0 + 30), (455, 94), (1032, 94), (1032, SY0 + 46)], C["text"], 2, bridge=True)
lab(880, 100, "E[c]", anchor="middle")
arr([(DX1 - 4, DY0 + 69), (714, DY0 + 69), (714, SY0 + 111), (SX0 + 14, SY0 + 111)], C["text"], 2)

# ================= C3. pairwise objective (right column, middle) =================
OX0, OX1, OY0, OY1 = 722, 1088, 400, 548
group("pairwise")
rect(OX0, OY0, OX1 - OX0, OY1 - OY0, C["coral_bg"], C["coral"], 2, 14)
section_title(OX0 + 14, OY0 + 32, 3, "Pairwise objective", C["coral_dk"])
for i, (a, b) in enumerate([("1755", "1741"), ("1805", "1775")]):
    y = OY0 + 48 + i * 46
    icon("scales", OX0 + 12, y + 2, 28, C["ret_dark"])
    chip(OX0 + 46, y, a, C["rel_bg"], C["green"], w=58, h=34, col=C["green"], bold=True, sw=1.8)
    text(OX0 + 116, y + 24, ">", 22, bold=True, anchor="middle")
    chip(OX0 + 128, y, b, "white", "#aab3bd", w=58, h=34)
rect(OX0 + 196, OY0 + 44, 158, 94, "white", "#efc3b3", 1.2, 8)
math(OX0 + 204, OY0 + 70, [("L", "n"), (" = ", "up"), ("L", "n"), ("GR", "sub")], 19)
math(OX0 + 204, OY0 + 94, [("+ λ", "up"), ("p", "sub"), ("L", "n"), ("pair", "sub"), (" + λ", "up"), ("c", "sub"), ("L", "n"), ("cont", "sub")], 19)
math(OX0 + 204, OY0 + 118, [("+ λ", "up"), ("s", "sub"), ("L", "n"), ("sib", "sub")], 19)
end()
arr([(930, SY1), (930, OY0)], C["text"], 2); lab(938, 392, "scores", bg=None)
arr([(1060, OY0), (1060, SY1)], C["red_up"], 2.4); lab(1052, 392, "w", C["red_up"], anchor="end", bold=True, bg=None)

# ================= C1. comparison set (under the model) =================
CX0, CX1, CY0, CY1 = 300, 706, 596, 728
group("comparison_set")
rect(CX0, CY0, CX1 - CX0, CY1 - CY0, C["coral_bg"], C["coral"], 2, 14)
section_title(CX0 + 14, CY0 + 30, 1, "Comparison set", C["coral_dk"])
rect(CX0 + 10, CY0 + 40, 262, 86, "white", "#efc3b3", 1.2, 8)
text(CX0 + 20, CY0 + 60, "retrieved cases", F, bold=True)
x = CX0 + 18
x = leaf(x, CY0 + 64, "1775", w=44, h=56) + 6
x = leaf(x, CY0 + 64, "1741", w=44, h=56) + 6
text(x + 10, CY0 + 96, "…", F, anchor="middle"); x += 22
x = leaf(x, CY0 + 64, "1755", rel=True, w=44, h=56)
rect(x + 4, CY0 + 96, 54, 22, "#fde7b5", "#e3b04b", 1, 5); text(x + 31, CY0 + 112, "rank 8", 16, "#8a5a00", anchor="middle")
text(CX0 + 285, CY0 + 92, "+", 28, C["coral_dk"], bold=True, anchor="middle")
rect(CX0 + 298, CY0 + 40, 100, 86, "white", "#efc3b3", 1.2, 8)
text(CX0 + 348, CY0 + 60, "missed", F, C["green"], bold=True, anchor="middle")
leaf(CX0 + 304, CY0 + 64, "1805", rel=True, w=44, h=56)
leaf(CX0 + 350, CY0 + 64, "1772", rel=True, w=44, h=56)
end()
# decoder (prefix tree) -> (1): retrieved cases
arr([(540, PY1), (540, CY0)], C["text"], 2)
lab(548, 586, "retrieved cases", bg=None)
# relevance labels -> (1): missed relevant cases
arr([(228, 571), (246, 571), (246, 680), (CX0, 680)], C["text"], 2)
for i, l in enumerate(["missed", "relevant", "cases"]):
    lab(240, 648 + i * 20, l, anchor="end", bg=None)
# (1) -> (2): cases to score
arr([(CX1, 662), (714, 662), (714, 386), (744, 386), (744, SY1)], C["text"], 2)
lab(752, 392, "cases to score", bg=None)
# (3) -> red update into the model
arr([(OX0, 520), (MX1 + 1, 520)], C["red_up"], 2.4, bridge=True)

# ================= D. inference (right column, bottom) =================
IX0, IX1, IY0, IY1 = 722, 1088, 582, 728
group("inference")
rect(IX0, IY0, IX1 - IX0, IY1 - IY0, "white", "#9aa9bd", 1.6, 14)
text(IX0 + 14, IY0 + 26, "Inference", 20, C["blue"], bold=True)
y1 = IY0 + 40
rect(IX0 + 14, y1, 112, 34, C["amber_bg"], C["amber"], 1.6, 8)
text(IX0 + 70, y1 + 23, "Query case", F, anchor="middle")
arr([(IX0 + 126, y1 + 17), (IX0 + 140, y1 + 17)], C["text"], 2)
rect(IX0 + 142, y1 - 2, 210, 38, C["ret_bg"], C["ret"], 1.6, 8)
chip(IX0 + 148, y1 + 3, "Encoder", "#d9dee4", C["ret"], w=92, h=28)
arr([(IX0 + 240, y1 + 17), (IX0 + 250, y1 + 17)], C["ret_dark"], 1.4)
chip(IX0 + 252, y1 + 3, "Decoder", "#d9dee4", C["ret"], w=94, h=28)
y2 = IY0 + 96
arr([(IX0 + 300, y1 + 36), (IX0 + 300, y1 + 46), (IX0 + 40, y1 + 46), (IX0 + 40, y2)], C["text"], 2)
rect(IX0 + 14, y2, 176, 36, C["blue_bg"], C["blue"], 1.8, 8)
badge(IX0 + 34, y2 + 18, 2, C["blue"], r=11)
text(IX0 + 52, y2 + 24, "Two-level score", F, C["blue"], bold=True)
arr([(IX0 + 190, y2 + 18), (IX0 + 206, y2 + 18)], C["text"], 2)
rect(IX0 + 208, y2, 144, 36, "white", "#9cbbe0", 1.2, 8)
text(IX0 + 216, y2 + 24, "case 1755", F)
rect(IX0 + 302, y2 + 7, 44, 22, C["blue"], r=11); text(IX0 + 324, y2 + 23, "1st", F, "white", bold=True, anchor="middle")
end()

# ================= legend =================
group("legend")
ly = 754
x = 22
def sw(fill, edge):
    global x
    rect(x, ly - 16, 26, 20, fill, edge, 1.4, 4); x += 32
sw(C["ret_bg"], C["ret"]); text(x, ly, "generative retrieval model", F); x += tw("generative retrieval model", F) + 22
badge(x + 12, ly - 6, 1, C["coral_dk"], r=11); badge(x + 38, ly - 6, 3, C["coral_dk"], r=11); x += 56
text(x, ly, "training parts", F); x += tw("training parts", F) + 22
badge(x + 12, ly - 6, 2, C["blue"], r=11); x += 30
text(x, ly, "ranking score", F); x += tw("ranking score", F) + 22
sw(C["rel_bg"], C["green"]); text(x, ly, "relevant case", F); x += tw("relevant case", F) + 22
arr([(x, ly - 6), (x + 30, ly - 6)], C["text"], 2.2); x += 36
text(x, ly, "data flow", F); x += tw("data flow", F) + 22
arr([(x, ly - 6), (x + 30, ly - 6)], C["red_up"], 2.4); x += 36
text(x, ly, "update", F); x += tw("update", F)
assert x < W - 10, x
end()

save("Fig3", W, H)
print("ok")
