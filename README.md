# Epistemic-State Estimator — A Simulation Testbed

Reference implementation and reproducibility package for the paper

> **A Prediction-Error Estimator for the Learner's Epistemic State: Simulation-Based Verification.**
> Juan Gabriel Sáenz, Ana Dolores Vargas, Hugo Franco — Universidad de La Sabana, Chía, Colombia.
> SmartTech-IC 2026 (Springer proceedings).

## What it is

A purely computational testbed. A **synthetic learner** with known latent knowledge `k`
answers probes at random (Bernoulli draw on `k`) and declares a confidence that may be
miscalibrated. A **prediction-error estimator** (Rescorla–Wagner-style rule) reconstructs
`k` from the outcomes alone — never from the declared confidence — and the gap between the
smoothed confidence and the estimate is used to diagnose the learner's calibration profile
(calibrated, overconfident, underconfident). Because the learner is defined by a formula,
the estimator's error can be measured exactly.

This is a research reference implementation, not a product: no language models, no
database, no user interface. It draws no conclusions about human learning.

## Layout

| File | Role |
|---|---|
| `aprendiz.py` | Synthetic learner: learn, respond, declare confidence |
| `predictor.py` | Estimator and the three rate rules (constant, decreasing `1/t`, floor) |
| `diagnostico.py` | Smoothed gap and profile classification |
| `experimento.py` | Runs experiments A, B, C (T turns × R runs, one generator per run); writes the CSVs |
| `config.yaml` | Every experiment parameter |
| `tablas_paper.py` | Prints every number of the paper's Tables 1–3 (mean ± SD over runs) |
| `sensibilidad_parametros.py` | Sensitivity analysis of the paper's Table 4 (seed 42 and 20 further seeds) |
| `figuras_bw.py` | The paper's three figures (print size, legible in black and white) |
| `metricas.py`, `sensibilidad.py`, `estabilidad.py`, `figuras.py` | Earlier analysis scripts (rate/learning-rate sweeps, seed stability, Spanish figures) |
| `tests.py` | Unit tests |
| `resultados/` | Raw per-run data (CSV) produced by the scripts above |

Convention used everywhere: the estimate stored for turn `t` is the belief held **before**
the outcome of turn `t` is observed (a one-step-ahead prediction). The diagnostic window is
turns 11–50.

## Reproducing the paper

```bash
python -m pip install -r requirements.txt
python tests.py                     # 7 unit tests
python experimento.py --all         # regenerates resultados/exp_*.csv (seed 42)
python tablas_paper.py              # Tables 1-3 and the numbers quoted in the text
python sensibilidad_parametros.py   # Table 4 -> resultados/sensibilidad_parametros.csv (about 1 minute)
python figuras_bw.py                # Figures 1-3 -> figuras/
```

The CSVs under `resultados/` are the exact outputs used in the paper, so `tablas_paper.py`
and `figuras_bw.py` also run directly on a fresh clone. Re-running `experimento.py`
reproduces them (identical up to floating-point rounding, about 1e-16).

## Parameters

`T = 200` turns, `R = 30` runs per configuration, base seed `42`; confidence noise
half-width `ρ = 0.05`; smoothing window `W = 10`; diagnostic window turns 11–50; threshold
`τ = 0.15`; miscalibration magnitude `δ = 0.30`; constant rate `α = 0.20`; floor
`α_min = 0.05`; initial belief `V0 = 0.5`.

## Main results (seed 42; mean ± SD over 30 runs)

- **Static target (Exp. A).** All three rules converge; the decreasing rate `1/t` is the
  most precise (error 0.034 ± 0.025 over the last 50 turns).
- **Moving target (Exp. B).** Over the last 50 turns the floor rate is closest to the target
  (0.017 ± 0.010), the constant rate oscillates (0.026 ± 0.008) and the decreasing rate
  freezes (0.169 ± 0.029). Over all 200 turns the floor and constant rules are tied
  (0.074 vs 0.078).
- **Calibration diagnosis (Exp. C, floor rate).** 79 of 90 runs classified correctly (87.8 %;
  chance 33.3 %).
- **Lag-induced bias.** Inside the diagnostic window the gap is shifted upward by about
  +0.08 for all three profiles, so calibrated learners tend to be labeled overconfident and
  underconfident learners calibrated. The shift equals the lag of the estimator minus the
  lag of the smoothed confidence.
- **Sensitivity (Table 4).** The shift does not depend on `V0` or `τ` and changes little
  with `δ`; accuracy does depend on `τ` and `δ`. The shift grows with the lag of the rate
  rule (decreasing +0.100, floor +0.082, constant +0.001) and is largest in early windows.
  With the constant rate the diagnosis reaches 97.4 ± 1.5 % over 20 seeds.

## Citation

Please cite the paper above. Machine-readable metadata is in `CITATION.cff`.

## License

MIT — see `LICENSE`. The license covers the code and data in this repository, not the text
of the paper.
