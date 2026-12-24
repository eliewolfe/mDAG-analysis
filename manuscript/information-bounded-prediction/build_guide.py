"""Draw the figures with ReportLab and build the illustrated note with pdfLaTeX."""

from math import atan2, comb, cos, log2, sin, sqrt
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import reportlab
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

ROOT = Path(__file__).resolve().parent
NAME = "generalized-fritz-prediction"
INK, TEXT, LINE = "#142D43", "#3E586B", "#CEDBE2"
BLUE, TEAL, RUST = "#245499", "#006B60", "#A23B17"
SKY, FOAM, SAND = "#E8F0FA", "#E2F3EE", "#FCEDE4"
WHITE, PALE = "#FFFFFF", "#F1F5F7"


def label(c, x, y, s, size=11, color=INK, bold=False, anchor="center"):
    c.setFont("VeraBold" if bold else "Vera", size)
    c.setFillColor(HexColor(color))
    draw = {"center": c.drawCentredString, "left": c.drawString, "right": c.drawRightString}
    draw[anchor](x, y - size * .34, s)


def box(c, x, y, width, height, color, radius=0):
    c.setFillColor(HexColor(color))
    c.roundRect(x, y, width, height, radius, fill=1, stroke=0)


def line(c, a, b, color=INK, lw=1.6, *, arrow=False, dashed=False):
    c.saveState()
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(lw)
    c.setLineCap(1)
    if dashed:
        c.setDash(3, 3)
    c.line(*a, *b)
    if arrow:
        x, y = b
        angle = atan2(y - a[1], x - a[0])
        p = c.beginPath()
        p.moveTo(x, y)
        for da in (.44, -.44):
            p.lineTo(x - 8 * cos(angle + da), y - 8 * sin(angle + da))
        p.close()
        c.setFillColor(HexColor(color))
        c.drawPath(p, stroke=0, fill=1)
    c.restoreState()


def network(c, name):
    """All panels keep the four reports fixed. Dashed spokes identify one source."""
    sites = dict(F=(21, 139), X=(146, 139), A=(77, 80), E=(146, 21))
    sources = {"U": ((44, 91), "FA"), "L": ((21, 21), "FE")}
    if name in ("H", "Gd"):
        sources.update(V=((191, 80), "XE"), R=((76, 43), "AE"))
    else:
        sources["W"] = ((118, 80), "XAE")
    edges = {"H": ("XA", "XE", "AE"), "Gd": ("FX", "XA", "XE", "AE"),
             "Gg": ("FX", "XA", "XE", "AE"), "Evans": ("AX", "AE")}[name]
    for edge in edges:
        a, b = (sites[v] for v in edge)
        angle = atan2(b[1] - a[1], b[0] - a[0])
        end = b[0] - 15.5 * cos(angle), b[1] - 15.5 * sin(angle)
        accent = edge == "FX" and name == "Gd"
        line(c, a, end, TEAL if accent else INK, 3.1 if accent else 2.15, arrow=True)
    for key, (source, targets) in sources.items():
        color = RUST if key == "W" and name == "Gg" else BLUE
        x, y = source
        for target in targets:
            line(c, source, sites[target], color, 2.35 if color == RUST else 1.85, dashed=True)
        box(c, x - 11, y - 11, 22, 22, color, 3)
        label(c, x, y, key, 14, WHITE, True)
    for key, (x, y) in sites.items():
        c.setFillColor(HexColor(WHITE))
        c.setStrokeColor(HexColor(INK))
        c.setLineWidth(2)
        c.circle(x, y, 14.5, fill=1, stroke=1)
        label(c, x, y, key, 16, INK, True)


def overlap(c):
    """A least-overlap arrangement of two reference events of mass 3/5."""
    for row, name in enumerate(("First report", "Second report")):
        y = 70 - row * 30
        label(c, 0, y, name, 11.5, INK, True, "left")
        for k in range(5):
            x = 120 + k * 77
            active = k < 2 * row or k >= 3 + 2 * row
            box(c, x, y - 13, 75, 26, PALE if active else TEAL if k == 2 else FOAM, 2)
            label(c, x + 37.5, y, "active" if active else "ref", 10.5,
                  TEXT if active else WHITE if k == 2 else TEAL, not active)
    line(c, (311.5, 25), (311.5, 18), TEAL, 1.4)
    label(c, 311.5, 9, "at least 1/5 in common", 11, TEAL, True)


def coupling(c):
    """The two conditional draws share both fields of one upstream report."""
    box(c, 0, 17, 144, 93, SKY, 5)
    label(c, 72, 91, "Draw U and L", 12, BLUE, True)
    label(c, 72, 63, "F = (Y, B)", 16, INK, True)
    label(c, 72, 36, "Keep both fields", 11, TEXT)
    for x, y in enumerate((97, 30)):
        box(c, 187, y - 28, 197, 56, SAND, 5)
        line(c, (144, 63.5), (181, y), INK, 1.6, arrow=True)
        label(c, 285.5, y + 10, "Draw W conditional on", 11, TEXT)
        label(c, 285.5, y - 10, f"g(F, W) = {x}", 13, RUST, True)
        line(c, (389, y), (421, y), INK, 1.6, arrow=True)
        box(c, 427, y - 28, 81, 56, INK, 5)
        label(c, 464, y, "A", 19, WHITE, True)
        label(c, 476, y - 6, str(x), 11, WHITE, True)


def information(c):
    """Compare the lower bound for a table with the upper bound from selection."""
    eps = 1 - 1 / sqrt(2)
    per_bit = 1 + eps * log2(eps) + (1 - eps) * log2(1 - eps)
    x0, scale = 81, 70
    cap = x0 + scale * log2(25)
    for i, n in enumerate((36, 37, 40)):
        y = 73 - 27 * i
        value = n * per_bit
        label(c, 0, y, f"{n} pairs", 11.5, INK, True, "left")
        box(c, x0, y - 7, scale * value, 14, BLUE)
        if value > log2(25):
            box(c, cap, y - 7, x0 + scale * value - cap, 14, RUST)
        label(c, 508, y, f"{value:.3f}", 11.5, INK, True, "right")
    line(c, (cap, 5), (cap, 91), INK, 1.6)
    label(c, cap, 105, "Selection limit   4.644 bits", 11, RUST, True)


def distances(c):
    """Binomial probabilities under the comparison law, with the shortfall region."""
    for j in range(28):
        x = 14 + 17.8 * j
        height = 625 * comb(27, j) / 2**27
        color = RUST if j < 9 else "#7191AA"
        box(c, x - 7.3, 22, 14.6, height, color)
        if j in (0, 4, 8, 9, 13, 14, 18, 22, 27):
            label(c, x, 9, str(j), 10.5, INK, j in (8, 9))
    line(c, (4, 22), (505, 22), INK, 1.0)
    line(c, (165.3, 22), (165.3, 114), RUST, 1.2, dashed=True)
    label(c, 78, 100, "0 to 8 mistakes", 11.5, RUST, True)
    label(c, 78, 79, "Each helps the guess", 10.8, INK)
    label(c, 78, 64, "beat nine mistakes.", 10.8, INK)
    label(c, 337, 90, "9 or more mistakes", 11.5, INK, True, "left")
    label(c, 337, 68, "These cannot help.", 10.8, TEXT, False, "left")


def build():
    for name, file in (("Vera", "Vera.ttf"), ("VeraBold", "VeraBd.ttf")):
        pdfmetrics.registerFont(TTFont(name, str(Path(reportlab.__file__).parent / "fonts" / file)))
    with TemporaryDirectory() as tmp:
        figures = {"overlap": (508, 85, overlap), "coupling": (508, 127, coupling),
                   "information": (508, 117, information), "distances": (508, 121, distances)}
        for graph in ("H", "Gd", "Gg", "Evans"):
            c = Canvas(str(Path(tmp) / (graph + ".pdf")), pagesize=(211, 160), invariant=1)
            network(c, graph)
            c.save()
        for name, (width, height, draw) in figures.items():
            c = Canvas(str(Path(tmp) / (name + ".pdf")), pagesize=(width, height), invariant=1)
            draw(c)
            c.save()
        shutil.copy(ROOT / (NAME + ".tex"), tmp)
        env = dict(os.environ, SOURCE_DATE_EPOCH="1704067200")
        for _ in range(2):
            result = subprocess.run(["pdflatex", "-halt-on-error", "-interaction=nonstopmode", NAME],
                                    cwd=tmp, capture_output=True, text=True, env=env)
            if result.returncode:
                raise SystemExit(result.stdout[-2000:])
        log = (Path(tmp) / (NAME + ".log")).read_text()
        for line_text in log.splitlines():
            if "Overfull" in line_text or "Warning" in line_text or "Missing character" in line_text:
                print(line_text)
        print(next(s for s in log.splitlines() if s.startswith("Output written on")))
        shutil.copy(Path(tmp) / (NAME + ".pdf"), ROOT)


if __name__ == "__main__":
    build()
