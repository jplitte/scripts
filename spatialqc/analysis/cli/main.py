"""
xenoqc.cli.main
---------------
Purpose:
    Entry point for the Typer-based CLI. Subcommands are grouped by module:
      - prep, qc, stats, deconv, denoise, report

Usage:
    $ xenoqc --help
    $ xenoqc qc --help
"""

import typer
from . import (
    qc as qc_cli,
    stats as stats_cli,
    prep as prep_cli,
    deconv as deconv_cli,
    denoise as denoise_cli,
    report as report_cli,
)

app = typer.Typer(no_args_is_help=True)
app.add_typer(prep_cli.app, name="prep")
app.add_typer(qc_cli.app, name="qc")
app.add_typer(stats_cli.app, name="stats")
app.add_typer(deconv_cli.app, name="deconv")
app.add_typer(denoise_cli.app, name="denoise")
app.add_typer(report_cli.app, name="report")

if __name__ == "__main__":
    app()
