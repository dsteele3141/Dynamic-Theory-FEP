# Dynamic-Theory-FEP

Code for the paper **"Recovery of the free energy principle from physics"** (D. Steele, Preprints.org (2026), https://doi.org/10.20944/preprints202612.1696.v1). Every derivation in the paper and its Supplemental Material is checked by a script or proof
in this repository. The Supplemental Material's code index (Table "Code index") maps each step, by tag,
to the files here and to the number of checks each run performs.

**Status: pre-publication.** The code is public for review. The release cited by the published paper
will be tagged at publication, after a full run from a clean environment, and the dependency pin below
will be fixed then.

## Contents

| folder | contents |
|---|---|
| `code/` | 61 Python scripts (numerical and symbolic checks) |
| `code/sage/` | 2 SageMath scripts |
| `code/lean/` | 4 Lean 4 modules (Gibbs variational principle, classical, continuous and quantum; composite Carathéodory) |
| `results/` | the output of each run, `<name>.out.txt` |
| `MANIFEST.txt` | every file with its SHA-256 and the number of checks its last run passed |

**Web pages** (`webpages/`, served at
<https://dsteele3141.github.io/Dynamic-Theory-FEP/webpages/>): the paper and the Supplemental
Material as web pages, every equation linked to its code here (tag `v1`); a code map; and an
Explainer that ties each step of the paper to the Supplemental Material and the code, at three
reading levels, with a list of known corrections at the top. Technical terms link to Wikipedia or
to a short note. Generated; text CC BY 4.0.

## Dependency

This repository builds on the code of the companion paper,
[Dynamic-Theory-GR-SM](https://github.com/dsteele3141/Dynamic-Theory-GR-SM), and declares it as a
dependency (Lean: `require` in `lakefile.lean`, pinned to tag `v1.1-cpc`). It copies none of its files.

## Running the checks

Python 3.10 with the versions in `requirements.txt` (NumPy 2.2, SciPy 1.15, SymPy 1.14):

```bash
pip install -r requirements.txt
bash run_all.sh                 # every Python script (and Sage, if `sage` is on the PATH)
```

Each script prints `CHECK ...: OK` for each check, ends with `ALL CHECKS PASSED`, and exits non-zero
on a failed assertion. Each also runs negative controls: cases in which a check must fail.
`run_all.sh` writes each output to `results/` and prints a summary. A single script runs as
`cd code && python3 <name>.py`.

Lean 4 (`v4.34.1`, Mathlib through the dependency):

```bash
lake update && lake exe cache get && lake build
bash run_all.sh --lean
```

Each Lean module ends in `#print axioms`, which reports only Lean's three standard axioms
(`propext`, `Classical.choice`, `Quot.sound`) and no `sorry`.

## Last full run

10 December 2026, Linux, a fresh Python 3.10 virtual environment built from `requirements.txt`: 60 of 61
Python scripts pass (431 checks in all, counted in `MANIFEST.txt`). The exception is expected:
`brownian_from_gas` tries to obtain the Langevin layer by brute-force thermalisation of a deterministic
gas, fails its four pre-specified checks (G1-G4), and is not cited for any result; it is kept as a
documented negative result. The four Lean modules compile against Mathlib `v4.34.1` with only the three
standard axioms. The Sage outputs are from the author's earlier run (SageMath was not installed for this
one).

## What a passing check establishes

A passing script shows that the stated identity, bound or limit holds for the cases it tests; numerical
checks are evidence, not proofs. The Supplemental Material states, for each result, which kind of
support it has (Lean proof, symbolic identity, numerical check or model simulation).

## Citation and licence

See `CITATION.cff`. MIT licence (`LICENSE`).
