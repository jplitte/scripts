#!/usr/bin/env python3
from __future__ import annotations

"""
st-build-reports

Create PDF reports by collating PNG figures in an output directory.

Outputs:
 - analytics_report.pdf     (species-mix analytics plots)
 - spatialqc_report.pdf     (QC/entropy/mixing plots)

Patterns are heuristic; you can override via flags.
"""

import argparse
from pathlib import Path
from typing import Iterable, List
import glob
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


def _gather_images(out_dir: Path, patterns: Iterable[str]) -> List[Path]:
    files: List[Path] = []
    for pat in patterns:
        files.extend([Path(p) for p in glob.glob(str(out_dir / pat))])
    # Dedupe and sort
    seen = set()
    uniq: List[Path] = []
    for p in sorted(files):
        if p.suffix.lower() == ".png" and p.exists() and p not in seen:
            uniq.append(p)
            seen.add(p)
    return uniq


def _pdf_from_images(images: List[Path], pdf_path: Path) -> bool:
    if not images:
        return False
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(pdf_path) as pdf:
        for img in images:
            fig = plt.figure(figsize=(8.27, 11.69))  # A4 portrait in inches
            ax = fig.add_axes([0, 0, 1, 1])
            ax.axis("off")
            try:
                im = plt.imread(str(img))
                ax.imshow(im)
            except Exception:
                # if read fails, skip this image
                plt.close(fig)
                continue
            pdf.savefig(fig)
            plt.close(fig)
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description="Build PDF reports from PNGs in out-dir")
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--analytics-patterns", nargs="*", default=[
        "scatter_*.png",
        "human_vs_pig_*.png",
        "analytics_*.png",
    ])
    ap.add_argument("--spatialqc-patterns", nargs="*", default=[
        "*_entropy*.png",
        "*mixing*.png",
        "*umi*scatter*.png",
        "*genes*hexbin*.png",
        "*complexity*.png",
        "*umap*.png",
        "*qc*.png",
    ])
    ap.add_argument("--typing-patterns", nargs="*", default=[
        "typing_*.png",
    ])
    ap.add_argument("--make-master", action="store_true", help="Attempt to concatenate PDFs into master_report.pdf (requires PyPDF2)")
    args = ap.parse_args()

    out = Path(args.out_dir)
    if not out.exists():
        raise SystemExit(f"[st-build-reports] out-dir not found: {out}")

    analytics_imgs = _gather_images(out, args.analytics_patterns)
    qc_imgs = _gather_images(out, args.spatialqc_patterns)
    typing_imgs = _gather_images(out, args.typing_patterns)

    wrote_any = False
    if _pdf_from_images(analytics_imgs, out / "analytics_report.pdf"):
        print(f"[st-build-reports] wrote {out / 'analytics_report.pdf'}")
        wrote_any = True
    if _pdf_from_images(qc_imgs, out / "spatialqc_report.pdf"):
        print(f"[st-build-reports] wrote {out / 'spatialqc_report.pdf'}")
        wrote_any = True
    if _pdf_from_images(typing_imgs, out / "typing_report.pdf"):
        print(f"[st-build-reports] wrote {out / 'typing_report.pdf'}")
        wrote_any = True
    # Optional master PDF
    if args.make_master:
        try:
            from PyPDF2 import PdfMerger  # type: ignore
            merger = PdfMerger()
            for name in ("analytics_report.pdf", "spatialqc_report.pdf", "typing_report.pdf"):
                pdfp = out / name
                if pdfp.exists():
                    merger.append(str(pdfp))
            if len(merger.pages) > 0:
                master = out / "master_report.pdf"
                with master.open("wb") as f:
                    merger.write(f)
                print(f"[st-build-reports] wrote {master}")
            merger.close()
        except Exception as e:
            print(f"[st-build-reports] WARN: could not build master report (install PyPDF2?): {e}")
    if not wrote_any:
        print("[st-build-reports] No matching images found; nothing to write.")


if __name__ == "__main__":
    main()
