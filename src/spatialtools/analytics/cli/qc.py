#!/usr/bin/env python3
from __future__ import annotations

"""
QC CLI wrapper

This exposes the existing xenotranscriptome QC CLI within the new spatialtools
layout. It dynamically imports the original script at
`RNA_diffusion_deconv/qc_cli.py` and delegates to its `main()`.

Later, we can migrate its code fully under spatialtools.analytics.
"""

import sys
from pathlib import Path
import importlib.util as _ilu


def _import_qc_script():
    # repo root is src/spatialtools/analytics/cli/qc.py -> parents[4]
    root = Path(__file__).resolve().parents[4]
    target = root / "RNA_diffusion_deconv" / "qc_cli.py"
    if not target.exists():
        raise SystemExit(f"[qc] underlying qc_cli.py not found at {target}")
    spec = _ilu.spec_from_file_location("_qc_cli_module", str(target))
    if spec is None or spec.loader is None:
        raise SystemExit("[qc] failed to load qc_cli module spec")
    mod = _ilu.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)  # type: ignore[attr-defined]
    return mod


def main() -> None:
    mod = _import_qc_script()
    if not hasattr(mod, "main"):
        raise SystemExit("[qc] qc_cli.py has no main()")
    mod.main()


if __name__ == "__main__":
    main()

