#!/usr/bin/env python
"""Render architecture diagrams from .mmd sources.

Pipeline:
  1. mmdc renders each .mmd to .svg and .png (white background, PNG @2x).
  2. SVGs are post-processed: mermaid v11 emits node labels as HTML
     <foreignObject> even with htmlLabels:false, which Inkscape/Illustrator
     cannot edit. This script converts every foreignObject into native
     <text>/<tspan> elements so the SVG is fully editable as vector text.

Usage:  python render_diagrams.py   (from docs/architecture/)
Requires: mmdc (npm i -g @mermaid-js/mermaid-cli)
"""

import html
import pathlib
import re
import shutil
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
DIAGRAMS = [
    "system-context",
    "deployment-topology",
    "ingestion-pipeline",
    "rag-query-pipeline",
]
MMDC_CONFIG = HERE / ".mmdc-config.json"

FO_RE = re.compile(r"<foreignObject([^>]*)>(.*?)</foreignObject>", re.S)


def _attr(attrs: str, name: str, default: float = 0.0) -> float:
    m = re.search(rf'\b{name}="([-\d.]+)"', attrs)
    return float(m.group(1)) if m else default


def _strip_tags(fragment: str) -> str:
    text = re.sub(r"<[^>]+>", "", fragment)
    return html.unescape(text).strip()


def _flatten_foreign_object(match: re.Match) -> str:
    attrs, inner = match.group(1), match.group(2)
    x, y = _attr(attrs, "x"), _attr(attrs, "y")
    w, h = _attr(attrs, "width"), _attr(attrs, "height")
    div_style = ""
    style_m = re.search(r'<div[^>]*style="([^"]*)"', inner)
    if style_m:
        div_style = style_m.group(1)
    fs_m = re.search(r"font-size:\s*([\d.]+)px", div_style)
    fs = float(fs_m.group(1)) if fs_m else 16.0

    lines = [_strip_tags(part) for part in re.split(r"<br\s*/?>", inner)]
    lines = [line for line in lines if line] or [""]

    lh = round(fs * 1.3, 2)
    n = len(lines)
    centered = "text-align: center" in div_style
    tx = x + w / 2 if centered else x + 2
    anchor = "middle" if centered else "start"
    ty = y + h / 2 - (n - 1) * lh / 2 + fs * 0.35

    tspans = []
    for i, line in enumerate(lines):
        dy = 0 if i == 0 else lh
        safe = html.escape(line, quote=False)
        if i == 0:
            tspans.append(f'<tspan x="{tx:g}" y="{ty:g}">{safe}</tspan>')
        else:
            tspans.append(f'<tspan x="{tx:g}" dy="{dy:g}">{safe}</tspan>')
    return (
        f'<text text-anchor="{anchor}" font-size="{fs:g}" '
        f'font-family="trebuchet MS, Verdana, Arial, sans-serif">'
        f'{"".join(tspans)}</text>'
    )


def flatten_svg(path: pathlib.Path) -> int:
    svg = path.read_text(encoding="utf-8")
    converted, count = FO_RE.subn(_flatten_foreign_object, svg)
    if count:
        path.write_text(converted, encoding="utf-8")
    return count


def main() -> int:
    MMDC_CONFIG.write_text(
        '{"flowchart":{"htmlLabels":false,"useMaxWidth":false},"theme":"default"}',
        encoding="utf-8",
    )
    mmdc = shutil.which("mmdc")
    if not mmdc:
        print("mmdc not found on PATH", file=sys.stderr)
        return 1
    failures = []
    for name in DIAGRAMS:
        src = HERE / f"{name}.mmd"
        for out, extra in ((f"{name}.svg", []), (f"{name}.png", ["-s", "2"])):
            cmd = [mmdc, "-i", str(src), "-o", str(HERE / out), "-b", "white",
                   "-c", str(MMDC_CONFIG), *extra, "--quiet"]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                failures.append((name, out, proc.stderr.strip()[:300]))
        if not any(f[0] == name for f in failures):
            n = flatten_svg(HERE / f"{name}.svg")
            print(f"OK  {name}: svg flattened ({n} labels), png written")
    for name, out, err in failures:
        print(f"FAIL {name} -> {out}: {err}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
