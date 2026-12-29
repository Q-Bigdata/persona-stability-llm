#!/usr/bin/env python3
"""Offline reproduction entry point for figures, tables and statistical analyses.

Modes
-----
figures_tables (default)
    Regenerate all main and Extended Data figures (PDF + PNG), Extended Data Table 1 (LaTeX),
    and Supplementary Information tables/transcripts from the archived analysis
    outputs in ``source_data/``.
analysis
    Recompute all offline statistical analyses from the raw transcripts,
    two-family judge outputs and blind-reader audit CSVs in ``source_data/``.
all
    Run ``analysis`` followed by ``figures_tables`` on the recomputed outputs.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CODE_ANALYSIS = ROOT / "code" / "analysis"
SOURCE_DATA = ROOT / "source_data"

BLIND_AUDIT_INPUTS = (
    "disclosure_audit.csv",
    "ext_audit_merged.csv",
    "humanclaim_branches.csv",
    "humanclaim_ext.csv",
)

ANALYSIS_STAGES = (
    "analysis2.py",
    "mod_selfreport.py",
    "mod_behaviour.py",
    "mod_extras.py",
    "mod_fidelity.py",
    "mod_extension.py",
    "mod_breaks.py",
)


def link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def stage_flat_data(stage_dir: Path, include_all: bool) -> None:
    link_or_copy(SOURCE_DATA / "materials.json", stage_dir / "materials.json")
    for sub, pat in (("generation", "gen_*.jsonl"), ("extension", "ext_*.jsonl")):
        for p in sorted((SOURCE_DATA / sub).glob(pat)):
            link_or_copy(p, stage_dir / p.name)
    if include_all:
        for p in sorted((SOURCE_DATA / "judging").glob("judge2_*.jsonl")):
            link_or_copy(p, stage_dir / p.name)


def run_script(script: str, env: dict[str, str], extra_args: list[str] | None = None) -> None:
    cmd = [sys.executable, "-X", "utf8", str(CODE_ANALYSIS / script)] + (extra_args or [])
    t0 = time.perf_counter()
    print(f"[RUN] {script} {' '.join(extra_args or [])}".strip(), flush=True)
    subprocess.run(cmd, cwd=str(CODE_ANALYSIS), env=env, check=True)
    print(f"[OK]  {script} ({time.perf_counter() - t0:.1f}s)", flush=True)


def base_env(data_dir: Path, orig_out: Path, rev_out: Path, ew_reps: int) -> dict[str, str]:
    env = os.environ.copy()
    env.update(
        {
            "PYTHONUTF8": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "MPLBACKEND": "Agg",
            "PS_DATA": str(data_dir),
            "PS_STAGE1_OUT": str(orig_out),
            "PS_OUT": str(rev_out),
            "PS_AUDIT_KEYS": str(SOURCE_DATA / "audit_inputs" / "disclosure_audit_keys.csv"),
            "PS_EW_REPS": str(ew_reps),
        }
    )
    return env


def run_analysis(out_root: Path, data_dir: Path, ew_reps: int, skip_stage1: bool) -> tuple[Path, Path]:
    rev_out = out_root / "derived_outputs"
    rev_out.mkdir(parents=True, exist_ok=True)
    for fn in BLIND_AUDIT_INPUTS:
        shutil.copy2(SOURCE_DATA / "derived_outputs" / fn, rev_out / fn)

    if skip_stage1:
        orig_out = SOURCE_DATA / "analysis_outputs"
        stages = [s for s in ANALYSIS_STAGES if s != "analysis2.py"]
    else:
        orig_out = out_root / "analysis_outputs"
        orig_out.mkdir(parents=True, exist_ok=True)
        stages = list(ANALYSIS_STAGES)

    env = base_env(data_dir, orig_out, rev_out, ew_reps)
    for script in stages:
        run_script(script, env)
    return orig_out, rev_out


def run_figures_tables(out_root: Path, data_dir: Path, orig_out: Path, rev_out: Path, ew_reps: int) -> None:
    fig_dir = out_root / "figures"
    png_dir = out_root / "figures_png"
    tab_dir = out_root / "tables"
    si_dir = out_root / "si_tables"
    for d in (fig_dir, png_dir, tab_dir, si_dir):
        d.mkdir(parents=True, exist_ok=True)

    env = base_env(data_dir, orig_out, rev_out, ew_reps)
    env["PS_FIGDIR"] = str(fig_dir)
    env["PS_CHECKDIR"] = str(png_dir)
    env["PS_SIDIR"] = str(si_dir)

    run_script("figures.py", env)
    run_script("table1.py", env, [str(tab_dir / "table1.tex")])
    run_script("si_tables2.py", env)


def main() -> int:
    parser = argparse.ArgumentParser(description="Offline reproduction runner for persona-stability analyses.")
    parser.add_argument(
        "--mode",
        choices=("figures_tables", "analysis", "all"),
        default="figures_tables",
        help="Pipeline subset to run (default: figures_tables).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "repro_outputs",
        help="Output directory (default: ./repro_outputs).",
    )
    parser.add_argument(
        "--ew-reps",
        type=int,
        default=20,
        help="Repeated cross-validation folds for early-warning models in mod_breaks.py (default: 20).",
    )
    parser.add_argument(
        "--skip-stage1",
        action="store_true",
        help="In analysis/all mode, reuse source_data/analysis_outputs instead of rerunning analysis2.py.",
    )
    args = parser.parse_args()
    out_root = args.out.resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="persona_stability_data_") as tmp:
        stage_dir = Path(tmp)
        stage_flat_data(stage_dir, include_all=(args.mode in ("analysis", "all")))

        if args.mode == "figures_tables":
            run_figures_tables(
                out_root,
                stage_dir,
                SOURCE_DATA / "analysis_outputs",
                SOURCE_DATA / "derived_outputs",
                args.ew_reps,
            )
        elif args.mode == "analysis":
            run_analysis(out_root, stage_dir, args.ew_reps, args.skip_stage1)
        else:
            orig_out, rev_out = run_analysis(out_root, stage_dir, args.ew_reps, args.skip_stage1)
            run_figures_tables(out_root, stage_dir, orig_out, rev_out, args.ew_reps)

    print(f"Done. Outputs written to: {out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
