"""tablas_paper.py - Prints every number reported in the paper's tables.

Reads the raw per-run CSVs written by experimento.py (resultados/exp_*.csv) and
prints, as mean +/- standard deviation over the R = 30 runs:

  Table 1  estimation error (last 50 turns) and Brier score, per rate rule
  Table 2  confusion matrix of the calibration diagnosis (Experiment C)
  Table 3  ideal vs. observed mean gap in the diagnostic window, and the lags
  Text     accuracy for the alternative diagnostic windows

Conventions (identical to the simulation code): the value stored for turn t is
the belief held BEFORE observing the outcome of turn t (one-step-ahead
prediction); the diagnostic window is turns 11..50.

Run from this directory after `python experimento.py --all`:
    python tablas_paper.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

VARIANTES = {"V_constante": "constant", "V_decreciente": "decreasing", "V_con_piso": "floor"}
DELTA = {"calibrado": 0.0, "sobreconfiado": 0.30, "subconfiado": -0.30}
EN = {"calibrado": "calibrated", "sobreconfiado": "overconfident", "subconfiado": "underconfident"}
TAU = 0.15


def leer(nombre: str) -> pd.DataFrame:
    return pd.read_csv(f"resultados/{nombre}_42.csv")


def por_corrida(df: pd.DataFrame, f) -> np.ndarray:
    return np.array([f(g) for _, g in df.groupby("corrida")])


def ms(x: np.ndarray) -> str:
    return f"{x.mean():.3f} +/- {x.std(ddof=1):.3f}"


def clasificar(g: float) -> str:
    return "sobreconfiado" if g > TAU else ("subconfiado" if g < -TAU else "calibrado")


def main() -> None:
    A, B = leer("exp_A_calibrado"), leer("exp_B_calibrado")
    C = {p: leer(f"exp_C_{p}") for p in DELTA}

    print("TABLE 1 - error |V - k| over the last 50 turns, and Brier score")
    for nombre, df in (("A", A), ("B", B)):
        T = df["turno"].max()
        for col, etiqueta in VARIANTES.items():
            err = por_corrida(df, lambda g: (g[g.turno > T - 50][col] - g[g.turno > T - 50].k_real).abs().mean())
            bri = por_corrida(df, lambda g: ((g[col] - g.o) ** 2).mean())
            print(f"  Exp {nombre}  {etiqueta:10s}  error {ms(err)}   Brier {ms(bri)}")
        print(f"  Exp {nombre}  oracle      Brier {ms(por_corrida(df, lambda g: ((g.k_real - g.o) ** 2).mean()))}")
        print(f"  Exp {nombre}  naive       Brier {ms(por_corrida(df, lambda g: ((0.5 - g.o) ** 2).mean()))}")
    for col, etiqueta in VARIANTES.items():
        todo = por_corrida(B, lambda g: (g[col] - g.k_real).abs().mean())
        print(f"  Exp B  {etiqueta:10s}  error over all 200 turns {ms(todo)}")
    d = por_corrida(B, lambda g: (g[g.turno > 150].V_constante - g[g.turno > 150].k_real).abs().mean()) \
        - por_corrida(B, lambda g: (g[g.turno > 150].V_con_piso - g[g.turno > 150].k_real).abs().mean())
    print(f"  Exp B  paired error difference constant - floor: {ms(d)}; floor better in {(d > 0).sum()}/30 runs")

    print("\nTABLE 2 - confusion matrix (rows: true, columns: estimated)")
    filas, total_ok = [], 0
    for p, df in C.items():
        gaps = por_corrida(df, lambda g: g[(g.turno >= 11) & (g.turno <= 50)].brecha.mean())
        pred = [clasificar(x) for x in gaps]
        cuenta = [pred.count(q) for q in DELTA]
        total_ok += pred.count(p)
        filas.append((p, gaps, cuenta))
        print(f"  {EN[p]:15s} {cuenta}")
    print(f"  accuracy {total_ok}/90 = {100 * total_ok / 90:.1f} %")

    print("\nTABLE 3 - mean gap in the diagnostic window (turns 11..50)")
    for p, gaps, _ in filas:
        df = C[p]
        w = df[(df.turno >= 11) & (df.turno <= 50)]
        lag_v = (w.k_real - w.V_con_piso).mean()
        lag_b = (w.k_real + DELTA[p] - w.b_suave).mean()
        print(f"  {EN[p]:15s} ideal {DELTA[p]:+.3f}  observed {gaps.mean():+.3f} +/- {gaps.std(ddof=1):.3f}"
              f"  shift {gaps.mean() - DELTA[p]:+.3f}  | estimator lag {lag_v:.3f}  declaration lag {lag_b:.3f}")

    over = C["sobreconfiado"].groupby("turno").agg(bmin=("b", "min"), bmax=("b", "max"), g=("brecha", "mean"))
    print(f"\nTEXT - ceiling: first saturated declaration at turn {over[over.bmax >= 1].index.min()}, "
          f"all saturated from turn {over[over.bmin < 1].index.max() + 1}, "
          f"mean overconfident gap below tau from turn {over[(over.g < TAU) & (over.index > 20)].index.min()}")

    print("\nTEXT - accuracy for alternative diagnostic windows (turns)")
    for ini, fin in ((11, 40), (11, 50), (11, 60), (16, 55), (21, 60), (11, 100), (51, 100)):
        ok = 0
        for p, df in C.items():
            gaps = por_corrida(df, lambda g: g[(g.turno >= ini) & (g.turno <= fin)].brecha.mean())
            ok += sum(clasificar(x) == p for x in gaps)
        print(f"  turns {ini}-{fin}: {ok}/90 = {100 * ok / 90:.1f} %")


if __name__ == "__main__":
    main()
