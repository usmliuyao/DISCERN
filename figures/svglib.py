"""Shared SVG helpers for the figure masters (split from build_fig1_svg.py).
Figure 1 SVG master (editable): layout from the approved GPT Image 2.5 mock, data from the paper.
Icons: Phosphor duotone (MIT). Every text is a real <text>, every region a named <g>.
Run: python3 build_fig1_svg.py  ->  fig1_master.svg, fig1_master.pdf, fig1_preview.png"""
import json, re, html
from PIL import ImageFont

ICON_DIR = "icons/package/assets/duotone/"
FONT = "Helvetica"
_pil = {}
def tw(s, size, bold=False):
    """text width in px, measured with Helvetica Neue"""
    k = (size, bold)
    if k not in _pil:
        _pil[k] = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", size, index=1 if bold else 0)
    return _pil[k].getlength(s)

C = dict(text="#2f3a48", sub="#5b6b7f", amber="#e8a33d", amber_bg="#fff3df", purple="#7b5ea7", lav_bg="#f1ecfb",
         grey="#8c96a3", grey_bg="#eef1f4", blue="#24528c", blue_bg="#e6effa", coral="#e07a5f", green="#2e7d4f",
         green_bg="#dff1e4", red="#c0392b", teal="#3a8f86", bluei="#3b6fb6", gold="#d9a400", rose="#c96f8a",
         slate="#5b6b7f", card="#ffffff", line="#d5dae1")
out = []
def add(s): out.append(s)
def esc(s): return html.escape(s, quote=False)

def icon(name, x, y, size, color):
    svg = open(ICON_DIR + name + "-duotone.svg").read()
    inner = re.sub(r"^<svg[^>]*>|</svg>$", "", svg.strip())
    add(f'<g class="icon" data-icon="{name}" transform="translate({x:.1f},{y:.1f}) scale({size/256:.4f})" fill="{color}">{inner}</g>')

def rect(x, y, w, h, fill, stroke="none", sw=1.5, r=12, dash=None, extra=""):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d} {extra}/>')

def text(x, y, s, size=14, color=None, bold=False, anchor="start", italic=False):
    fw = ' font-weight="bold"' if bold else ""
    fs = ' font-style="italic"' if italic else ""
    add(f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size}" fill="{color or C["text"]}"{fw}{fs} text-anchor="{anchor}">{esc(s)}</text>')

def rich(x, y, parts, size, hl_words=(), color=None, hl=True):
    """one line of text; words in hl_words get a green highlight box (when hl)"""
    cx = x
    for p in parts:
        w = tw(p, size)
        if hl and p.strip().strip(",.") in hl_words:
            rect(cx - 2, y - size * 0.85, w + 4, size * 1.15, C["green_bg"], r=3)
        cx += w
    gfill = ' fill="' + C["green"] + '"'
    spans = "".join("<tspan" + (gfill if hl and p.strip().strip(",.") in hl_words else "") + ">" + esc(p) + "</tspan>" for p in parts)
    add(f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size}" fill="{color or C["text"]}" xml:space="preserve">' + spans + "</text>")

def arrow(x1, y1, x2, y2, color, sw=2, dash=None, head=True):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    add(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{sw}"{d}'
        + (f' marker-end="url(#ah-{color[1:]})"' if head else "") + "/>")

def group(gid):
    add(f'<g id="{gid}" inkscape:label="{gid}" inkscape:groupmode="layer">')
def end(): add("</g>")


def marker_defs(colors):
    add("<defs>")
    for col in colors:
        add(f'<marker id="ah-{col[1:]}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
            f'<path d="M0,0 L10,5 L0,10 z" fill="{col}"/></marker>')
    add("</defs>")

def save(name, W, H):
    add("</svg>")
    open(name + ".svg", "w").write("\n".join(out))
    import cairosvg
    cairosvg.svg2pdf(url=name + ".svg", write_to=name + ".pdf")
    cairosvg.svg2png(url=name + ".svg", write_to=name + "_preview.png", output_width=W * 2)


def wrap(s, size, width, bold=False):
    """greedy word wrap to a pixel width (Helvetica metrics)"""
    lines, cur = [], ""
    for w in s.split():
        t = (cur + " " + w).strip()
        if cur and tw(t, size, bold) > width:
            lines.append(cur); cur = w
        else:
            cur = t
    return lines + [cur]

# Print rule (JKSU-CIS / Springer): lettering 8-12 pt at the final width. Canvases are 1100 px wide and are
# printed at 174 mm = 493 pt at most, so 1 px = 0.448 pt and the smallest font is 18 px (8.1 pt).
MIN_FONT = 18
