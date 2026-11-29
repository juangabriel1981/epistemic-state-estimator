"""sensibilidad_parametros.py - Sensitivity of the Experiment C diagnosis.

Varies, one at a time, the quantities that are set by design:

  - V0    : estimator's initial belief            (default 0.5)
  - tau   : diagnostic threshold margin           (default 0.15)
  - delta : profile shift magnitude               (default 0.30)
  - rule  : rate rule that feeds the diagnostic   (default: floor / 'con_piso')
  - alpha : value of a constant rate, as a finer sweep of the rate rule
  - window: diagnostic window, in turns           (default: 11-50)

Each setting is evaluated (a) with the paper's base seed (42) and (b) over 20
independent base seeds (1..20), so that differences can be read against the
seed-to-seed variability. One evaluation = 3 profiles x R = 30 runs = 90 runs.

The estimator and the diagnostic are the project's own modules. The learner is
re-implemented locally only because DELTA_PERFIL is fixed in aprendiz.py; it
consumes the random stream in the same order, so the default setting reproduces
the paper's 79/90 = 87.8 % exactly (checked at start-up).

Run from this directory:  python sensibilidad_parametros.py
Writes: resultados/sensibilidad_parametros.csv
"""
from __future__ import annotations

import csv
import os

import numpy as np

from diagnostico import diagnosticar, perfil_final
from predictor import construir_reglas, estimar, tasa_constante

T, R, RHO = 200, 30, 0.05
K0, ETA = 0.30, 0.02
ALPHA_FIJO, ALPHA_MIN, VENTANA = 0.20, 0.05, 10
DIAG_INI, DIAG_FIN = 10, 50          # 0-based indices [10, 50) = turns 11..50
SEED_PAPER = 42
SEEDS_MULTI = list(range(1, 21))
PERFIL_INDICE = {"calibrado": 0, "sobreconfiado": 1, "subconfiado": 2}
REGLAS = construir_reglas(ALPHA_FIJO, ALPHA_MIN)


def learner(delta: float, rng: np.random.Generator):
    """Same three steps and same RNG order as aprendiz.simular_aprendiz."""
    k = float(K0)
    o_hist, b_hist = [], []
    for _ in range(T):
        k = k + ETA * (1.0 - k)
        o = 1 if rng.random() < k else 0
        b = float(np.clip(k + delta + rng.uniform(-RHO, RHO), 0.0, 1.0))
        o_hist.append(o)
        b_hist.append(b)
    return o_hist, b_hist


def evaluar(seed: int, V0=0.5, tau=0.15, dmag=0.30, regla="con_piso",
            alpha=None, ventana_diag=(DIAG_INI, DIAG_FIN)):
    """Return (accuracy %, correct per profile, mean gap shift) for one seed.

    `alpha` (if given) replaces the rate rule by a constant rate of that value.
    `ventana_diag` is the diagnostic window as 0-based indices [ini, fin)."""
    regla_tasa = tasa_constante(alpha) if alpha is not None else REGLAS[regla]
    ini, fin = ventana_diag
    deltas = {"calibrado": 0.0, "sobreconfiado": +dmag, "subconfiado": -dmag}
    correctos, shifts = {}, []
    for perfil, d in deltas.items():
        ok = 0
        for c in range(R):
            rng = np.random.default_rng([seed, PERFIL_INDICE[perfil], c])
            o, b = learner(d, rng)
            V = estimar(o, regla_tasa, V0=V0)
            _, brecha, _ = diagnosticar(b, V, ventana=VENTANA, umbral=tau)
            ok += perfil_final(brecha, tau, ini, fin) == perfil
            shifts.append(float(np.mean(brecha[ini:fin])) - d)
        correctos[perfil] = ok
    acc = 100.0 * sum(correctos.values()) / (3 * R)
    return acc, correctos, float(np.mean(shifts))


def main() -> None:
    base_acc, base_ok, _ = evaluar(SEED_PAPER)
    assert sum(base_ok.values()) == 79, "default setting must reproduce 79/90"
    print(f"sanity: seed {SEED_PAPER}, defaults -> {base_acc:.1f} %  {base_ok}")

    barridos = (
        [("V0", v, dict(V0=v)) for v in (0.1, 0.3, 0.5, 0.7, 0.9)]
        + [("tau", t, dict(tau=t)) for t in (0.10, 0.125, 0.15, 0.175, 0.20)]
        + [("delta", d, dict(dmag=d)) for d in (0.20, 0.25, 0.30, 0.35, 0.40)]
        + [("rule", r, dict(regla=r)) for r in ("decreciente", "con_piso", "constante")]
        + [("alpha", a, dict(alpha=a)) for a in (0.10, 0.15, 0.20, 0.30, 0.50)]
        + [("window", f"{i + 1}-{f}", dict(ventana_diag=(i, f)))
           for i, f in ((10, 40), (10, 50), (10, 60), (15, 55), (20, 60), (10, 100), (50, 100))]
    )
    filas = []
    for nombre, valor, kw in barridos:
        acc42, ok42, sh42 = evaluar(SEED_PAPER, **kw)
        multi = [evaluar(s, **kw) for s in SEEDS_MULTI]
        accs = np.array([m[0] for m in multi])
        shs = np.array([m[2] for m in multi])
        filas.append([
            nombre, valor, f"{acc42:.1f}",
            ok42["calibrado"], ok42["sobreconfiado"], ok42["subconfiado"],
            f"{sh42:+.3f}", f"{accs.mean():.1f}", f"{accs.std(ddof=1):.1f}",
            f"{shs.mean():+.3f}", f"{shs.std(ddof=1):.3f}",
        ])
        print(f"  {nombre:5s} = {str(valor):11s} seed42 {acc42:5.1f} % "
              f"(cal {ok42['calibrado']:2d}, over {ok42['sobreconfiado']:2d}, "
              f"under {ok42['subconfiado']:2d}; shift {sh42:+.3f})   "
              f"20 seeds {accs.mean():5.1f} +/- {accs.std(ddof=1):.1f} % "
              f"(shift {shs.mean():+.3f} +/- {shs.std(ddof=1):.3f})")

    os.makedirs("resultados", exist_ok=True)
    ruta = os.path.join("resultados", "sensibilidad_parametros.csv")
    with open(ruta, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["parametro", "valor", "acc_seed42_pct", "ok_cal_seed42",
                    "ok_over_seed42", "ok_under_seed42", "shift_seed42",
                    "acc_20seeds_mean_pct", "acc_20seeds_sd_pct",
                    "shift_20seeds_mean", "shift_20seeds_sd"])
        w.writerows(filas)
    print("->", ruta)


if __name__ == "__main__":
    main()
