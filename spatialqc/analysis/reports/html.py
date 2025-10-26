"""
xenoqc.reports.html
-------------------
Purpose:
    Stitch PNG figures found in an output directory into a tiny single-page HTML report.

API:
    >>> from xenoqc.reports.html import stitch
    >>> fp = stitch(Path("out"), list(Path("out").glob("*.png")))
    >>> print(fp)
"""

from pathlib import Path
from typing import List


def stitch(outdir: Path, figures: List[Path]) -> Path:
    outdir.mkdir(parents=True, exist_ok=True)
    html = [
        '<!doctype html><html><head><meta charset="utf-8"><title>XenoQC Report</title>',
        "<style>body{font-family:sans-serif;max-width:1000px;margin:2rem auto}img{max-width:100%}</style>",
        "</head><body><h1>XenoQC Report</h1>",
    ]
    for f in figures:
        if f.exists():
            html.append(f"<h2>{f.name}</h2><img src='{f.name}'/>")
    html.append("</body></html>")
    fp = outdir / "index.html"
    fp.write_text("\n".join(html), encoding="utf-8")
    return fp
