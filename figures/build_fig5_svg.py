"""Figure 5 (case study) SVG master: the first twelve cases of the running example under three models (run 1).
Same style as Fig. 1 / Fig. 3. Canvas 1100 px (1 px = 0.448 pt at 174 mm), smallest font 18 px.
Data: paper_journal/figures/data/example_lists.json. Run: python3 build_fig5_svg.py -> fig5_master.svg/.pdf/_preview.png"""
import json
from svglib import *

EX = json.load(open("../paper_journal/figures/data/example_lists.json"))
COLS = [("base s42", "Charge-first generative retrieval", "#eef1f4"), ("ID-only s42", "DISCERN w/o similarity term", "#e07a5f"),
        ("DISCERN s42", "DISCERN", "#24528c")]
# short fact phrase and category of every case in the three top-12 lists (read from the ELAM texts)
FACT = {"1755": ("licences sold", "lic"), "1787": ("licences sold", "lic"), "1758": ("licences sold", "lic"),
        "1765": ("licences sold", "lic"), "1769": ("accounts opened", "lic"),
        "1775": ("bathhouse deeds", "prop"), "1804": ("forged deeds", "prop"), "1806": ("deeds for a loan", "prop"),
        "1817": ("registry records", "prop"), "1748": ("deed for residency", "prop"),
        "1741": ("tour-guide cards", "cert"), "1756": ("worker permits", "cert"), "1770": ("engineer titles", "cert"),
        "1779": ("plant permits", "cert"), "1780": ("police ID", "cert"), "1811": ("residence permits", "cert"),
        "1737": ("divorce papers", "cert"), "1783": ("forgery workshop", "seal"), "1774": ("seal workshop", "seal")}
CAT = {"lic": ("coins", "#2e7d4f", "licences or accounts sold"), "prop": ("house", "#3a8f86", "forged property papers"),
       "cert": ("certificate", "#c96f8a", "other forged certificates"), "seal": ("stamp", "#c0392b", "forgery of seals")}
EXPO, F = "#c9a227", MIN_FONT
W, H, N = 1100, 712, 12
CW, X0, GAP, Y0, RH = 290, 14, 100, 92, 44

add(f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape" '
    f'width="{W}" height="{H}" viewBox="0 0 {W} {H}">')
rect(0, 0, W, H, "white", r=0)
pos = {}
FULL = {k: [r['leaf'] for r in EX['lists'][k]] for k, _, _ in COLS}
TRACK = ['1755', '1758', '1769', '1775', '1741', '1756', '1811']
SY = Y0 + N * RH + 26   # first label below the rows
pill = {}
for c, (key, name, col) in enumerate(COLS):
    x = X0 + c * (CW + GAP)
    group(f"column_{c}")
    rect(x, 10, CW, 40, col, "#8c96a3" if c == 0 else "none", 1.5, 8)
    hs = 20 if tw(name, 20, True) < CW - 16 else 18
    text(x + CW / 2, 37, name, hs, "#44546a" if c == 0 else "white", bold=True, anchor="middle")
    text(x + 30, 78, "rank", F, C["sub"], anchor="end"); text(x + 80, 78, "facts", F, C["sub"])
    text(x + CW - 8, 78, "popularity", F, C["sub"], anchor="end")
    for i, r in enumerate(EX["lists"][key][:N]):
        y = Y0 + i * RH
        leaf, rel = r["leaf"], r["grade"] > 0
        pos[(c, leaf)] = y + RH / 2
        if rel:
            rect(x + 2, y + 2, CW - 4, RH - 4, C["green_bg"], C["green"], 2, 8)
        else:
            add(f'<line x1="{x+6}" y1="{y+RH}" x2="{x+CW-6}" y2="{y+RH}" stroke="#e3e7ec" stroke-width="1"/>')
        text(x + 30, y + 29, str(i + 1), F, C["sub"], anchor="end")
        phrase, cat = FACT[leaf]; ic, icol, _ = CAT[cat]
        icon(ic, x + 40, y + 8, 28, icol)
        if cat == "lic":
            rect(x + 74, y + 2, tw(phrase, F, True) + 12, 24, C["green_bg"], r=5)
        text(x + 80, y + 20, phrase, F, C["green"] if cat == "lic" else C["text"], bold=True)
        text(x + 80, y + 39, "case " + leaf, F, C["sub"])
        e = r["exposure"]
        rect(x + CW - 44, y + 10, 38, 24, "#f6ecc8", EXPO, 1.2, 12)
        text(x + CW - 25, y + 28, str(e), F, "#7a5f08", bold=True, anchor="middle")
    end()

def ordinal(n):
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"

def rank(c, leaf):
    L = FULL[COLS[c][0]]
    return L.index(leaf) + 1 if leaf in L else None

def pill_at(cx, cy, lab, col):
    w = tw(lab, F) + 12
    rect(cx - w / 2, cy - 12, w, 24, "white", col, 1.5, 12)
    text(cx, cy + 6, lab, F, col, anchor="middle")
    return w

for leaf in sorted(TRACK, key=lambda l: l == "1755"):
    col = CAT[FACT[leaf][1]][1]
    sw = 3.6 if leaf == "1755" else 2.2
    group(f"rank_line_{leaf}")
    for g in range(2):
        r1, r2 = rank(g, leaf), rank(g + 1, leaf)
        in1, in2 = r1 is not None and r1 <= N, r2 is not None and r2 <= N
        gx1 = X0 + g * (CW + GAP) + CW + 4; gx2 = gx1 + GAP - 8
        if in1 and in2:
            y1, y2 = pos[(g, leaf)], pos[(g + 1, leaf)]; dx = (gx2 - gx1) * 0.5
            add(f'<path d="M{gx1},{y1} C{gx1+dx},{y1} {gx2-dx},{y2} {gx2},{y2}" fill="none" stroke="{col}" stroke-width="{sw}" stroke-linecap="round"/>')
            for qx, qy in ((gx1, y1), (gx2, y2)):
                add(f'<circle cx="{qx}" cy="{qy}" r="4.2" fill="{col}"/>')
        elif in1:    # leaves the top 12: label with its rank in the next list
            y1 = pos[(g, leaf)]; lab = ordinal(r2) if r2 else ">30"
            cx, cy = gx1 + 34, y1 + 12
            add(f'<path d="M{gx1},{y1} C{gx1+10},{y1} {cx-26},{cy} {cx-22},{cy}" fill="none" stroke="{col}" stroke-width="{sw}"/>')
            add(f'<circle cx="{gx1}" cy="{y1}" r="4.2" fill="{col}"/>'); pill_at(cx, cy, lab, col)
        elif in2:    # enters the top 12: label with its rank in the previous list
            y2 = pos[(g + 1, leaf)]; lab = ordinal(r1) if r1 else ">30"
            cx, cy = gx2 - 34, y2 - 12
            add(f'<path d="M{cx+22},{cy} C{cx+26},{cy} {gx2-10},{y2} {gx2},{y2}" fill="none" stroke="{col}" stroke-width="{sw}"/>')
            add(f'<circle cx="{gx2}" cy="{y2}" r="4.2" fill="{col}"/>'); pill_at(cx, cy, lab, col)
    end()

group("legend")
y = Y0 + N * RH + 32
xx = X0
rect(xx, y - 17, 24, 24, C["green_bg"], C["green"], 2, 4); text(xx + 32, y, "relevant case", F); xx += 32 + tw("relevant case", F) + 30
for k in ["lic", "prop", "cert", "seal"]:
    ic, icol, lab = CAT[k]
    icon(ic, xx, y - 20, 26, icol); text(xx + 32, y, lab, F); xx += 32 + tw(lab, F) + 26
y += 34
rect(X0, y - 18, 38, 25, "#f6ecc8", EXPO, 1.2, 12); text(X0 + 19, y, "8", F, "#7a5f08", bold=True, anchor="middle")
text(X0 + 48, y, "popularity: training queries with the case labelled relevant", F)
xx = X0 + 48 + tw("popularity: training queries with the case labelled relevant", F) + 40
pill_at(xx + 24, y - 6, "13th", C["sub"]); text(xx + 58, y, "rank in the adjacent list, outside its top 12", F)
end()
save("fig5_master", W, H)
print("ok")
