"""Figure 1 SVG master, version A (full page, sideways), v2: lettering >= 8 pt at 174 mm.
Canvas 1100 px wide (1 px = 0.448 pt at 174 mm), smallest font 18 px. Data: paper, first training run, seed 42.
Old 1600 px layout: build_fig1_svg_v1.py.  Run: python3 build_fig1_svg.py -> fig1_master.svg/.pdf/_preview.png"""
from svglib import *
C.update(dict(purple="#44546a", lav_bg="#f4f6f8"))  # no purple: charge/decoding in dark slate

W, H = 1100, 642
HLW = ("sold", "licences", "bank", "accounts")
CASES = {
    "1755": dict(exp=8, rel=True, icon=("coins", "gold"), facts="sold company licences and bank accounts"),
    "1787": dict(exp=9, rel=False, icon=("coins", "gold"), facts="sold company licences and bank accounts"),
    "1775": dict(exp=7, rel=False, icon=("bathtub", "slate"), facts="forged property certificates for a bathhouse"),
    "1741": dict(exp=14, rel=False, icon=("identification-card", "teal"), facts="bought 4 forged tour-guide certificates"),
    "1783": dict(exp=12, rel=False, icon=("stamp", "red"), facts="ran a workshop forging certificates"),
}
ROW_A = [(1, "1775"), (2, "1741"), (3, "1787"), None, (8, "1755")]
ROW_B = [(1, "1755"), (2, "1787"), (3, "1783"), (4, "1741")]
F = MIN_FONT  # 18 px = 8.1 pt at 174 mm

def parts(line):
    """split a line into words and spaces so that rich() can highlight single words"""
    ws = line.split(" ")
    return [p for i, w in enumerate(ws) for p in ([w] if i == 0 else [" ", w])]

add(f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape" '
    f'width="{W}" height="{H}" viewBox="0 0 {W} {H}">')
marker_defs([C["amber"], C["purple"], C["green"], C["sub"]])
rect(0, 0, W, H, "white", r=0)

# ---------- query column ----------
group("query_card")
rect(8, 8, 230, H - 16, C["amber_bg"], C["amber"], 2.5, 14)
text(123, 40, "Query case", 22, bold=True, anchor="middle")
text(123, 64, "(awaiting decision)", F, C["sub"], anchor="middle")
icon("file-text", 85, 74, 72, C["slate"]); icon("seal-check", 131, 116, 30, C["red"])
for i, ln in enumerate(wrap("Defendants registered shell companies and sold their business licences and bank accounts", F, 204)):
    rich(22, 180 + i * 24, parts(ln), F, HLW)
for k, (ic, colk, lab) in enumerate([("buildings", "amber", "companies"), ("identification-card", "teal", "licences"),
                                     ("credit-card", "bluei", "accounts"), ("coins", "gold", "sold")]):
    x0 = 20 + (k % 2) * 106; y0 = 312 + (k // 2) * 84
    rect(x0, y0, 98, 76, "white", C["line"], 1, 10)
    icon(ic, x0 + 32, y0 + 6, 34, C[colk]); text(x0 + 49, y0 + 64, lab, F, anchor="middle")
end()

# ---------- step 1: charge, then case ----------
group("step1_generate_charge_then_case")
rect(250, 8, 842, 140, C["lav_bg"], C["purple"], 2.5, 14)
text(266, 38, "Step 1 · Generate the charge, then the case", 20, C["purple"], bold=True)
arrow(238, 94, 248, 94, C["amber"], 4)
rect(266, 56, 176, 76, "white", C["grey"], 1.4, 10)
icon("bank", 276, 74, 40, C["slate"]); text(324, 88, "2,363 cases", F, bold=True); text(324, 112, "97 charges", F, C["sub"])
arrow(444, 94, 476, 94, C["purple"], 2.2)
rect(480, 52, 302, 86, "white", C["purple"], 2.2, 10)
icon("scales", 490, 70, 48, C["purple"])
text(548, 78, "Art. 280(1)", 20, C["purple"], bold=True)
text(548, 102, "forging official certificates", F); text(548, 126, "90 cases", F, C["sub"])
arrow(784, 94, 812, 94, C["purple"], 2.2)
rect(816, 52, 262, 86, C["green_bg"], C["green"], 1.6, 10)
icon("check-circle", 826, 74, 40, C["green"])
text(874, 84, "30 decoded cases,", F, C["green"], bold=True); text(874, 110, "all under Art. 280(1)", F, C["green"])
end()

group("step2_rank_under_charge")
rect(250, 158, 842, H - 166, "#fafafa", C["grey"], 2, 14)
text(266, 188, "Step 2 · Rank the 30 cases under the same legal charge", 20, bold=True)
end()

CW, CH, GAP = 152, 146, 10
def card(x, y, rank, cid, row):
    c = CASES[cid]; rel = c["rel"]
    add(f'<g id="card_{row}_case{cid}">')
    rect(x, y, CW, CH, "white", C["green"] if rel else C["line"], 2.8 if rel else 1.2, 10)
    add(f'<circle cx="{x+17}" cy="{y+20}" r="13" fill="{C["blue"] if row == "b" else "#44546a"}"/>')
    text(x + 17, y + 26.5, str(rank), F, "white", bold=True, anchor="middle")
    icon(c["icon"][0], x + 34, y + 7, 26, C[c["icon"][1]])
    text(x + 64, y + 27, cid, 20, bold=True)
    lines = wrap(c["facts"], F, CW - 16)
    assert len(lines) <= 3, (cid, lines)
    for j, ln in enumerate(lines):
        rich(x + 8, y + 54 + j * 21, parts(ln), F, HLW, hl=(row == "b" and cid in ("1755", "1787")))
    for d in range(c["exp"]):  # one dot per training query with the case labelled relevant
        add(f'<circle cx="{x + 12 + d * 9.6}" cy="{y + 112}" r="3.6" fill="{C.get("expo", "#c9a227")}"/>')
    bw = 86 if rel else 108
    rect(x + CW / 2 - bw / 2, y + 120, bw, 22, C["green"] if rel else "#e6e6e6", r=11)
    text(x + CW / 2, y + 137, "relevant" if rel else "not labelled", F, "white" if rel else "#555555", bold=rel, anchor="middle")
    add("</g>")

def row(gid, y, title, formula, items, tint, edge, tcol, outcome, ok, rid):
    group(gid)
    rect(262, y, 818, 212, tint, edge, 1.8, 12)
    text(276, y + 26, title, 20, tcol, bold=True)
    assert tw(formula, F) < 790, formula
    text(276, y + 50, formula, F, C["sub"])
    x = 274
    for it in items:
        if it is None:
            text(x + 10, y + 140, "…", 26, C["sub"], anchor="middle"); x += 22; continue
        card(x, y + 60, it[0], it[1], rid); x += CW + GAP
    xo = 952
    add(f'<line x1="{xo}" y1="{y+70}" x2="{xo}" y2="{y+200}" stroke="{C["line"]}" stroke-width="1.5"/>')
    text(xo + 64, y + 96, "most similar", F, bold=True, anchor="middle")
    text(xo + 64, y + 118, "case:", F, bold=True, anchor="middle")
    text(xo + 64, y + 148, outcome, 24, bold=True, anchor="middle")
    icon("check-circle" if ok else "x-circle", xo + 44, y + 156, 40, C["green"] if ok else C["red"])
    end()

row("row_a_charge_first_generative_retrieval", 198, "(a) Charge-first generative retrieval",
    "ranked by generation probability, learned from the training labels of each case",
    ROW_A, C["grey_bg"], C["grey"], "#44546a", "rank 8", False, "a")
row("row_b_DISCERN", 418, "(b) DISCERN", "trained to compare the facts of each case with the query case",
    ROW_B, C["blue_bg"], C["blue"], C["blue"], "rank 1", True, "b")

group("matching_fact_line")
add(f'<path d="M123,474 C123,560 190,550 266,548" fill="none" stroke="{C["green"]}" stroke-width="2.4" '
    f'stroke-dasharray="7 5" marker-end="url(#ah-{C["green"][1:]})"/>')
text(22, 512, "same facts", F, C["green"], bold=True)
end()

group("legend")
add(f'<circle cx="28" cy="568" r="5" fill="#c9a227"/>'); text(40, 574, "one training query", F)
text(40, 596, "with the case", F)
text(40, 618, "labelled relevant", F)
end()
save("fig1_master", W, H)
print("ok")
