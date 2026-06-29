from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import minimal_phasefield_benchmark as mpb
import pytest


def test_stationary_profile_second_order_convergence() -> None:
    errors = []
    for n in [81, 161, 321]:
        xh, d_num, d_ex = mpb.solve_stationary_profile_fd(a=0.5, l0=0.15, N=n)
        l2 = float((mpb.trapezoid((d_num - d_ex) ** 2, xh) / mpb.trapezoid(d_ex ** 2, xh)) ** 0.5)
        errors.append(l2)
    assert errors[0] > errors[1] > errors[2]
    assert errors[0] / errors[1] > 3.2
    assert errors[1] / errors[2] > 3.2


def test_homogeneous_peak_matches_local_formula() -> None:
    cfg = mpb.PF1DConfig(beta=0.0)
    result = mpb.simulate_bar(cfg, schedule_mode="default")
    summary = mpb.baseline_summary(result)
    peak_formula = mpb.local_peak_force_formula(cfg)
    rel_err = abs(summary["peak_load"] - peak_formula) / peak_formula
    assert rel_err < 1.0e-4


@pytest.mark.skipif(os.getenv("RUN_FULL_BUNDLE") != "1", reason="set RUN_FULL_BUNDLE=1 to run the full bundle test")
def test_publication_bundle_structure(tmp_path: Path) -> None:
    outdir = tmp_path / "outputs_publication"
    data = mpb.run_publication_bundle(outdir)
    assert (outdir / "analysis_summary.json").exists()
    assert (outdir / "run_metadata.json").exists()
    assert (outdir / "tables" / "mesh_convergence.csv").exists()
    assert (outdir / "figures" / "Figure_3_peak_and_local_law.png").exists()
    with (outdir / "tables" / "defect_amplitude_sensitivity.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert rows[0]["beta"] == "0"
    assert len(rows) == 4
    assert data["summary"]["baseline"]["peak_error_beta0"] < 1.0e-4
