# M4 Reproduction

## Commands

```powershell
# CPU smoke (minimal compute; decision SMOKE_ONLY)
.venv\Scripts\seedcode.exe mesh research-m4 --device cpu --smoke --output outputs/meshconcept/m4_smoke

# Formal frozen-protocol confirmation (CUDA, max 8 GPU-hours)
.venv\Scripts\seedcode.exe mesh research-m4 --device cuda --max-hours 8 --stage all --output outputs/meshconcept/m4

# Individual protocol stages
.venv\Scripts\seedcode.exe mesh research-m4 --device cuda --max-hours 8 --stage development --output outputs/meshconcept/m4
.venv\Scripts\seedcode.exe mesh research-m4 --device cuda --max-hours 8 --stage audit --output outputs/meshconcept/m4
.venv\Scripts\seedcode.exe mesh research-m4 --device cuda --max-hours 8 --stage confirmation --output outputs/meshconcept/m4
# or single scientific stages stage_a .. stage_h
```

## Commit history

- Current HEAD: `efcc5f0b4d3ec3557754d01aaf26c2dfad542ee7`
- Recent commits:

```text
efcc5f0 Render resolved M4 device name in report metadata
dabb2c2 Fix M4 descriptive statistics extraction for boolean success outcomes
a7f9afd Harden stochastic-target abstention checks and record frozen M4 protocol hash
a5952e5 Freeze M4 protocol and implement isolated discovery, memory, reuse and evaluation pipeline
0cf8cb7 Complete M3 formal confirmation, evidence archive and PROCEED decision
```

## Artifacts

The formal output workspace is `outputs/meshconcept/m4/`; key artifacts are copied
into this evidence directory.  Tests: `tests/meshconcept/test_m4_research.py` plus the
full preserved historical regression suite.  `docs/meshconcept/m4_spec.md` and
`docs/meshconcept/m4_protocol.md` document design and frozen protocol.
