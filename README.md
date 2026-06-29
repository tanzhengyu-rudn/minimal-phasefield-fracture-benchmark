# Minimal phase-field fracture benchmark in NumPy

This repository contains a small one-dimensional AT2 phase-field fracture benchmark written in NumPy. It is intended for verification, teaching, regression checks, and quick debugging before moving to larger 2D/3D fracture codes.

The script regenerates the figures, tables, and numerical values used in the accompanying SoftwareX submission.

## Repository layout

```text
minimal-phasefield-fracture-benchmark/
├── minimal_phasefield_benchmark.py
├── minimal_phasefield_benchmark.ipynb
├── requirements.txt
├── requirements-dev.txt
├── pyproject.toml
├── CITATION.cff
├── LICENSE
├── Licence.txt
├── tests/
│   └── test_reference_checks.py
├── outputs_publication/
│   ├── tables/
│   ├── figures/
│   ├── run_metadata.json
│   └── analysis_summary.json
└── .github/workflows/
    └── tests.yml
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate     # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

For tests:

```bash
pip install -r requirements-dev.txt
```

## Quick run

```bash
python minimal_phasefield_benchmark.py --profile quick --outdir outputs_quick
```

This writes a small `run_metadata.json` file and is useful for checking that the environment works.

## Reproduce the publication outputs

```bash
python minimal_phasefield_benchmark.py --outdir outputs_publication
```

The command writes CSV tables, figure files, and metadata under `outputs_publication/`.

## Regression checks

```bash
pytest -q
```

By default, the tests check the stationary-profile convergence and the homogeneous-bar peak load. The full publication-bundle check is slower and can be run separately with `RUN_FULL_BUNDLE=1 pytest -q`.

## Scope

This is not a full 2D/3D fracture package. It does not include mixed-mode fracture, adaptive meshing, monolithic solvers, contact, dynamics, or multiphysics coupling. The purpose is to keep the benchmark short enough to inspect and reproduce.

## Citation

Before public release, update `CITATION.cff` with the final author names. The repository URL is prefilled for the GitHub account `tanzhengyu-rudn`; confirm it after the repository is created. After the SoftwareX article is accepted, add the article DOI here as well.

## License

MIT License. See `LICENSE` and `Licence.txt`.
