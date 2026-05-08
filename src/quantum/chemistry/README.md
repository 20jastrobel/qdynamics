# Chemistry prototype

Scope:
- electronic-only
- Psi4 front-end
- RHF closed-shell only
- blocked spin-orbital ordering only
- chemistry-folder-local ADAPT core
- no boson / phonon encoding yet

Local env:
- conda env path: `src/quantum/chemistry/conda-env`
- run commands from repo root with `PYTHONPATH` set to the repo root

H2 prototype:
```bash
PYTHONPATH=$(pwd) src/quantum/chemistry/conda-env/bin/python \
  -m src.quantum.chemistry.prototype_h2 \
  --bond-length 0.7414 \
  --basis sto-3g
```

Generic molecule prototype:
```bash
PYTHONPATH=$(pwd) src/quantum/chemistry/conda-env/bin/python \
  -m src.quantum.chemistry.prototype_molecule \
  --geometry 'H 0 0 0; H 0 0 0.7414' \
  --basis sto-3g
```

Checked-in LiH/STO-3G static benchmark fixture:
- path: `test_support/molecular_problem_lih_sto3g.json`
- molecule: neutral LiH, RHF closed shell, STO-3G
- geometry: `Li 0.0 0.0 0.0`, `H 0.0 0.0 1.595`
- units: Angstrom
- generated dimensions: 6 spatial orbitals / 12 spin orbitals, `(n_alpha, n_beta) = (2, 2)`
- provenance/rationale: the fixed `1.595 Å` bond length is the repo's LiH/STO-3G benchmark geometry, chosen as the auditable checked-in fixture for canonical molecular ADAPT wiring rather than regenerated during normal tests.

Regenerate only when Psi4 is available locally; normal tests and static runs load
the checked-in JSON and do not import Psi4:
```bash
PYTHONPATH=$(pwd) src/quantum/chemistry/conda-env/bin/python - <<'PY'
import json
from pathlib import Path
from src.quantum.chemistry.psi4_adapter import load_restricted_closed_shell_problem_from_psi4

problem = load_restricted_closed_shell_problem_from_psi4(
    geometry_spec="Li 0.0 0.0 0.0\nH 0.0 0.0 1.595",
    basis="sto-3g",
    charge=0,
    multiplicity=1,
    units="angstrom",
    reference="rhf",
    scf_type="pk",
)
Path("test_support/molecular_problem_lih_sto3g.json").write_text(
    json.dumps(problem.to_jsonable(), indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
)
PY
```

Chemistry-local smoke check:
```bash
PYTHONPATH=$(pwd) src/quantum/chemistry/conda-env/bin/python \
  -m src.quantum.chemistry.smoke_h2
```

Current outputs default into `src/quantum/chemistry/` unless `--output-json` overrides them.

Vibronic H2 prototype:
```bash
PYTHONPATH=$(pwd) src/quantum/chemistry/conda-env/bin/python \
  -m src.quantum.chemistry.prototype_h2_vibronic \
  --bond-length 0.7414 \
  --bond-step 0.01 \
  --basis sto-3g \
  --n-ph-max 3 \
  --boson-encoding binary
```

Vibronic H2 smoke check:
```bash
PYTHONPATH=$(pwd) src/quantum/chemistry/conda-env/bin/python \
  -m src.quantum.chemistry.smoke_h2_vibronic
```

Bosons now:
- electronic H2 path remains fermions-only
- vibronic H2 path reuses repo boson encoding from `src/quantum/hubbard_latex_python_pairs.py`
- current vibronic model is one quantized H-H stretch mode with linear coupling from finite-difference `dH/dR`
- current coupling derivative is overlap-aligned to the center MO basis before finite differencing
- this is still a prototype vibronic model, not a full nonadiabatic derivative-coupling treatment
