"""Figure 3 SVG master (v3): DISCERN framework, Training | Inference, lettering >= 8 pt at 174 mm.
Same structure as v2 (build_fig3_svg_v2.py, approved 2026-10-01): DISCERN = (1) comparison set, (2) two-level score,
(3) pairwise objective, which train the charge-first generative retriever; at inference only (2) is used.
Canvas 1100 px (1 px = 0.448 pt at 174 mm), smallest font 18 px; the text of v2 is shortened to fit, the
explanations it dropped are in the caption and Section 4."""
from svglib import *

W, H = 1100, 636
F = MIN_FONT
C.update(dict(ret="#8c96a3", ret_bg="#eef1f4", ret_dark="#44546a", coral_bg="#fdf1ea", coral_dk="#b4472c",
              blue_bg="#e8f0fa", train_bg="#fffaf6", inf_bg="#f5f9fd"))

add(f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape" '
    f'width="{W}" height="{H}" viewBox="0 0 {W} {H}">')
marker_defs([C["text"], C["coral_dk"], C["green"], C["blue"], C["ret_dark"]])
rect(0, 0, W, H, "white", r=0)

def doc(x, y, s=1.0, edge=None):
    """judgment document: page with folded corner, text lines and a red court seal"""
    w, h, f = 22 * s, 28 * s, 7 * s
    e = edge or C["ret_dark"]
    add(f'<g class="doc"><path d="M{x:.1f},{y:.1f} h{w-f:.1f} l{f:.1f},{f:.1f} v{h-f:.1f} h{-w:.1f} z" fill="white" stroke="{e}" stroke-width="{1.4*s:.2f}" stroke-linejoin="round"/>'
        f'<path d="M{x+w-f:.1f},{y:.1f} v{f:.1f} h{f:.1f}" fill="#e3e7ec" stroke="{e}" stroke-width="{1.1*s:.2f}"/>')
    for i in range(4):
        x2 = x + (w - 5 * s if i < 3 else 11 * s)
        add(f'<line x1="{x+4*s:.1f}" y1="{y+(9+i*4)*s:.1f}" x2="{x2:.1f}" y2="{y+(9+i*4)*s:.1f}" stroke="#9aa5b2" stroke-width="{1.1*s:.2f}"/>')
    add(f'<circle cx="{x+w-5*s:.1f}" cy="{y+h-6*s:.1f}" r="{4*s:.1f}" fill="#e05a47" stroke="white" stroke-width="{0.8*s:.2f}"/></g>')

def arr(points, col=None, sw=2.2):
    col = col or C["text"]
    d = "M" + " L".join(f"{x},{y}" for x, y in points)
    add(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="{sw}" stroke-linejoin="round" marker-end="url(#ah-{col[1:]})"/>')

def para(x, y, s, width, size=F, col=None, bold=False, lh=21, anchor="start", maxl=4):
    ls = wrap(s, size, width, bold)
    assert len(ls) <= maxl, ls
    for i, l in enumerate(ls):
        text(x, y + i * lh, l, size, col, bold=bold, anchor=anchor)
    return y + (len(ls) - 1) * lh

def badge(cx, cy, n, col):
    add(f'<circle cx="{cx}" cy="{cy}" r="12.5" fill="white" stroke="{col}" stroke-width="2"/>'); text(cx, cy + 6.5, str(n), F, col, bold=True, anchor="middle")

def case_row(x, y, w, label, status=None, h=None):
    h = h or 34 + 21 * label.count("\n")
    """status: None (relevance unknown at inference), 'rel', 'non'"""
    edge = C["green"] if status == "rel" else "#c3c8ce"
    rect(x, y, w, h, "#eef8f1" if status == "rel" else "white", edge, 1.8 if status == "rel" else 1.1, 7)
    doc(x + 6, y + 4, 0.92, C["green"] if status == "rel" else None)
    for i, l in enumerate(label.split("\n")):
        assert tw(l, F, status == "rel") < w - 36, l
        text(x + 32, y + 23 + i * 21, l, F, C["green"] if status == "rel" else None, bold=status == "rel")

def part(x, w, n, title, purpose, edge, bg, tcol, gid):
    group(gid)
    rect(x, 100, w, 458, bg, edge, 1.8, 12)
    badge(x + 22, 124, n, tcol)
    para(x + 42, 130, title, w - 50, F, tcol, bold=True, lh=21, maxl=2)
    return para(x + 12, 182, purpose, w - 22, F, tcol, lh=21)

# ============ outer frame ============
rect(4, 8, W - 8, H - 12, "white", C["ret_dark"], 2.2, 14)
rect(4, 8, 150, 40, C["ret_dark"], r=10); text(79, 37, "DISCERN", 24, "white", bold=True, anchor="middle")
# legend: what is kept from the base model and what DISCERN adds
rect(200, 18, 26, 20, C["ret_bg"], C["ret"], 1.4, 5); text(234, 34, "base model, kept", F, C["ret_dark"])
rect(420, 18, 26, 20, C["coral_bg"], C["coral"], 1.4, 5); rect(450, 18, 26, 20, C["blue_bg"], C["blue"], 1.4, 5)
text(484, 34, "added by DISCERN", F, C["coral_dk"], bold=True)
rect(680, 18, 26, 20, C["amber_bg"], C["amber"], 1.4, 5); text(714, 34, "training data and query", F)

# ============ TRAINING ============
group("training")
rect(12, 56, 756, H - 64, C["train_bg"], "#f1c6b4", 1.4, 12)
text(26, 84, "Training", 22, bold=True)
# input: training query case and relevance labels
rect(24, 100, 96, 176, C["amber_bg"], C["amber"], 1.8, 10)
text(72, 126, "Training", F, bold=True, anchor="middle"); text(72, 148, "query", F, bold=True, anchor="middle")
text(72, 170, "case", F, bold=True, anchor="middle"); doc(56, 192, 1.45, C["amber"])
rect(24, 300, 96, 104, C["amber_bg"], C["amber"], 1.8, 10)
icon("tag", 52, 308, 40, C["amber"]); text(72, 368, "relevance", F, anchor="middle"); text(72, 390, "labels", F, anchor="middle")
arr([(120, 190), (128, 190)], C["text"], 2.2)

# charge-first generative retriever (the model being trained)
group("training_retriever")
rx, rw = 130, 120
rect(rx, 100, rw, 382, C["ret_bg"], C["ret"], 1.6, 12)
for i, l in enumerate(["Charge-first", "generative", "retrieval", "model"]):
    text(rx + rw / 2, 124 + i * 21, l, F, C["ret_dark"], bold=True, anchor="middle")
rect(rx + 10, 200, rw - 20, 38, "#d9dee4", C["ret"], 1.1, 8); text(rx + rw / 2, 225, "Encoder", F, C["ret_dark"], bold=True, anchor="middle")
arr([(rx + rw / 2, 239), (rx + rw / 2, 252)], C["ret_dark"], 1.8)
rect(rx + 10, 254, rw - 20, 72, "#d9dee4", C["ret"], 1.1, 8)
for i, l in enumerate(["Decoder:", "charge,", "then case"]):
    text(rx + rw / 2, 274 + i * 21, l, F, C["ret_dark"], bold=(i == 0), anchor="middle")
arr([(rx + rw / 2, 327), (rx + rw / 2, 340)], C["ret_dark"], 1.8)
rect(rx + 10, 342, rw - 20, 128, "white", C["ret"], 1.1, 8, dash="4 3")
icon("scales", rx + rw / 2 - 17, 346, 34, C["ret_dark"])
text(rx + rw / 2, 400, "Art. 280(1)", F, C["ret_dark"], anchor="middle")
cx = rx + rw / 2
add(f'<path d="M{cx},{406} V{416} M{cx-32},{426} V{416} H{cx+32} V{426} M{cx},{416} V{426}" fill="none" stroke="{C["ret_dark"]}" stroke-width="1.4"/>')
for k in (-1, 0, 1):
    doc(cx + k * 32 - 11, 430, 1.0)
end()
arr([(250, 300), (262, 300)], C["text"], 2.2)

# (1) comparison set
x1, w1 = 264, 158
y = part(x1, w1, 1, "Comparison set", "adds the relevant cases missed",
         C["coral"], C["coral_bg"], C["coral_dk"], "part1_comparison_set")
text(x1 + 12, 270, "retrieved:", F, C["sub"])
for j, (lab, st) in enumerate([("tour-guide", "non"), ("workshop", "non"), ("licences", "rel")]):
    case_row(x1 + 8, 280 + j * 40, w1 - 16, lab, st)
arr([(x1 + w1 / 2, 434), (x1 + w1 / 2, 404)], C["green"], 2)
text(x1 + 12, 456, "missed:", F, C["green"], bold=True)
case_row(x1 + 8, 464, w1 - 16, "forged deed\nfor a loan", "rel")
end()
arr([(72, 404), (72, 500), (x1 + 6, 500)], C["text"], 1.8)
arr([(x1 + w1, 300), (x1 + w1 + 10, 300)], C["text"], 2.2)

# (2) two-level score
x2, w2 = 434, 158
part(x2, w2, 2, "Two-level score", "compares the texts of query and case",
     C["blue"], C["blue_bg"], C["blue"], "part2_two_level_score")
doc(x2 + 16, 238, 1.15, C["amber"]); icon("magnifying-glass", x2 + w2 / 2 - 18, 236, 36, C["blue"]); doc(x2 + w2 - 42, 238, 1.15)
for k, (ic, colk) in enumerate([("identification-card", "teal"), ("credit-card", "bluei"), ("coins", "gold")]):
    rect(x2 + 14 + k * 46, 284, 40, 36, "white", C["green"], 1.1, 6); icon(ic, x2 + 20 + k * 46, 288, 28, C[colk])
rect(x2 + 10, 334, w2 - 20, 50, "white", C["line"], 1.1, 8)
text(x2 + w2 / 2, 355, "generation", F, anchor="middle"); text(x2 + w2 / 2, 376, "probability", F, anchor="middle")
add(f'<circle cx="{x2+w2/2}" cy="{399}" r="12" fill="white" stroke="{C["blue"]}" stroke-width="2"/>')
text(x2 + w2 / 2, 406, "+", 22, C["blue"], bold=True, anchor="middle")
rect(x2 + 10, 414, w2 - 20, 50, "white", C["line"], 1.1, 8)
text(x2 + w2 / 2, 435, "w × text", F, anchor="middle"); text(x2 + w2 / 2, 456, "similarity", F, anchor="middle")
arr([(x2 + w2 / 2, 466), (x2 + w2 / 2, 484)], C["text"], 1.8)
rect(x2 + 10, 486, w2 - 20, 58, "#d4e3f5", C["blue"], 1.4, 8)
text(x2 + w2 / 2, 509, "score of", F, C["blue"], bold=True, anchor="middle"); text(x2 + w2 / 2, 531, "each case", F, C["blue"], bold=True, anchor="middle")
end()
arr([(x2 + w2, 300), (x2 + w2 + 10, 300)], C["text"], 2.2)

# (3) pairwise objective
x3, w3 = 604, 156
part(x3, w3, 3, "Pairwise objective", "ranks relevant cases above non-relevant ones",
     C["coral"], C["coral_bg"], C["coral_dk"], "part3_pairwise_objective")
icon("scales", x3 + w3 / 2 - 30, 262, 60, C["ret_dark"])
doc(x3 + 16, 326, 1.0, C["green"]); text(x3 + w3 / 2, 346, "above", F, C["sub"], anchor="middle"); doc(x3 + w3 - 38, 326, 1.0)
rect(x3 + 8, 370, w3 - 16, 150, "white", C["line"], 1.1, 8)
text(x3 + w3 / 2, 394, "training loss", F, bold=True, anchor="middle")
for j, t in enumerate(["pairwise (3)", "generation", "charge kept", "among siblings"]):
    # the generation loss is the base model's objective (grey); the other terms are added by DISCERN (coral)
    text(x3 + 18, 424 + j * 30 - (8 if j == 3 else 0), ("+ " if j < 3 else "   ") + t, F,
         C["ret_dark"] if j == 1 else C["coral_dk"], bold=False)
end()

# update loop: from the loss back to the retriever and to the weight w in (2)
group("update_loop")
arr([(x3 + w3 / 2, 558), (x3 + w3 / 2, 600), (rx + rw / 2, 600), (rx + rw / 2, 484)], C["coral_dk"], 2.4)
arr([(x2 + w2 / 2, 600), (x2 + w2 / 2, 560)], C["coral_dk"], 2.4)
text(x1 + w1 / 2, 592, "update", 20, C["coral_dk"], bold=True, anchor="middle")
end()
end()

# ============ INFERENCE ============
group("inference")
ix, iw = 778, 310
rect(ix, 56, iw, H - 64, C["inf_bg"], "#b9cde6", 1.4, 12)
text(ix + 14, 84, "Inference", 22, bold=True)
rect(ix + 10, 98, iw - 20, 82, C["amber_bg"], C["amber"], 1.8, 10)
doc(ix + 20, 110, 1.15, C["amber"])
text(ix + 56, 120, "Query case", F, bold=True)
para(ix + 56, 142, "shell companies' licences and bank accounts sold", iw - 76, F, lh=20, maxl=2)
arr([(ix + iw / 2, 181), (ix + iw / 2, 194)], C["text"], 1.8)
rect(ix + 10, 196, iw - 20, 76, C["ret_bg"], C["ret"], 1.6, 10)
text(ix + iw / 2, 218, "the same model, trained", F, C["ret_dark"], bold=True, anchor="middle")
rect(ix + 20, 228, 104, 36, "#d9dee4", C["ret"], 1.1, 7); text(ix + 72, 252, "Encoder", F, C["ret_dark"], bold=True, anchor="middle")
arr([(ix + 124, 246), (ix + 140, 246)], C["ret_dark"], 1.8)
rect(ix + 142, 228, iw - 162, 36, "#d9dee4", C["ret"], 1.1, 7)
text(ix + 142 + (iw - 162) / 2, 252, "Decoder", F, C["ret_dark"], bold=True, anchor="middle")
arr([(ix + iw / 2, 273), (ix + iw / 2, 290)], C["text"], 1.8)
rect(ix + 10, 292, iw - 20, 148, "white", "#c3c8ce", 1.2, 10)
text(ix + 20, 314, "retrieved, by generation prob.", F, C["sub"])
for j, f in enumerate(["tour-guide certificates", "forgery workshop", "licences and accounts"]):
    case_row(ix + 18, 324 + j * 38, iw - 36, f)
arr([(ix + iw / 2, 441), (ix + iw / 2, 456)], C["text"], 1.8)
rect(ix + 60, 458, iw - 120, 40, C["blue_bg"], C["blue"], 1.8, 10)
badge(ix + 84, 478, 2, C["blue"]); text(ix + 104, 484, "Two-level score", F, C["blue"], bold=True)
arr([(ix + iw / 2, 499), (ix + iw / 2, 514)], C["text"], 1.8)
rect(ix + 10, 516, iw - 20, 108, "white", C["blue"], 1.4, 10)
text(ix + 20, 538, "ranked cases", F, bold=True)
rect(ix + 18, 546, iw - 36, 34, "#eef4fb", "#9cbbe0", 1, 7); doc(ix + 24, 550, 0.92)
text(ix + 50, 569, "licences and accounts", F)
rect(ix + iw - 62, 554, 36, 20, C["blue"], r=10); text(ix + iw - 44, 569, "1st", F, "white", bold=True, anchor="middle")
case_row(ix + 18, 584, iw - 36, "tour-guide certificates")
end()
save("fig3_master", W, H)
print("ok")
