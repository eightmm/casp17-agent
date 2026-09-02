# Per-model config files

One YAML per upstream model. Each holds the venv path, weights path, and
model-specific knobs. Created when the corresponding wrapper lands in
`src/casp17/fold/<model>.py`.

Planned files:
- `af3.yaml`         — AlphaFold3 (custom MSA, weights gated)
- `boltz2.yaml`      — Boltz-2 (native affinity head)
- `boltz2x.yaml`     — Boltz-2x (steered)
- `chai1.yaml`       — Chai-1
- `protenix.yaml`    — Protenix v2 (open AF3 reproduction)
- `diffdock.yaml`    — DiffDock-L
- `vina.yaml`        — AutoDock Vina
- `gnina.yaml`       — GNINA (initial ranker backend)
- `posebusters.yaml` — PoseBusters validity rules

Schema (proposed):

```yaml
name: boltz2
venv: external/.venvs/boltz
weights: external/weights/boltz2/
device: cuda
defaults:
  num_recycles: 3
  diffusion_steps: 200
notes: |
  Native affinity head returns log Kd; convert to nM in score.affinity.
```
