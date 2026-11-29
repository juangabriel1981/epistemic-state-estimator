"""estabilidad.py — Estabilidad de los hallazgos frente a la semilla.

Re-ejecuta los tres experimentos para varias semillas (no solo la 42 del paper)
y reporta media +/- desviacion estandar de las metricas clave, mas una
comprobacion de si cada hallazgo cualitativo se sostiene en TODAS las semillas.

No escribe CSV ni toca resultados/: corre en memoria reutilizando los modulos
del proyecto (aprendiz, predictor, diagnostico). No usa LLM, BD ni GUI.

Uso:  python estabilidad.py            # semillas 1..10
      python estabilidad.py 1 2 3 42   # semillas dadas
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import yaml

RESULTADOS_DIR = "resultados"

from aprendiz import simular_aprendiz
from diagnostico import diagnosticar, perfil_final
from predictor import construir_reglas, estimar

PERFIL_INDICE = {"calibrado": 0, "sobreconfiado": 1, "subconfiado": 2}
VARIANTES = ["V_constante", "V_decreciente", "V_con_piso"]
ULTIMOS = 50


def cfg() -> dict:
    """Return the 'defaults' section of config.yaml (shared experiment parameters)."""
    with open("config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)["defaults"]


def una_corrida(seed, perfil, corrida, k0, eta, d):
    """Replica exactamente la generacion de experimento.py para una corrida."""
    rng = np.random.default_rng([seed, PERFIL_INDICE[perfil], corrida])
    turnos = simular_aprendiz(k0=k0, eta=eta, perfil=perfil, T=d["T"], rng=rng, rho=d["rho"])
    k = np.array([t.k_real for t in turnos])
    o = [t.o for t in turnos]
    b = [t.b for t in turnos]
    reglas = construir_reglas(d["alpha_fijo"], d["alpha_min"])
    V = {n: np.array(estimar(o, r)) for n, r in reglas.items()}
    return k, np.array(o, float), b, V


def metricas_semilla(seed, d):
    """Calcula, para una semilla, las metricas titulares de A, B y C."""
    R, T = d["R"], d["T"]
    out = {}

    # --- Exp A (estatico) y Exp B (dinamico): error |V-k| por variante ---
    for exp, (k0, eta) in {"A": (0.70, 0.0), "B": (0.30, 0.02)}.items():
        err = {v: [] for v in VARIANTES}
        brier = {v: [] for v in VARIANTES}
        for c in range(R):
            k, o, _b, V = una_corrida(seed, "calibrado", c, k0, eta, d)
            for v, nombre in zip(VARIANTES, ["constante", "decreciente", "con_piso"]):
                Vv = V[nombre]
                err[v].append(np.abs(Vv[-ULTIMOS:] - k[-ULTIMOS:]).mean())
                brier[v].append(np.mean((Vv - o) ** 2))
        out[f"err_{exp}"] = {v: float(np.mean(err[v])) for v in VARIANTES}
        out[f"brier_{exp}"] = {v: float(np.mean(brier[v])) for v in VARIANTES}

    # --- Exp C (diagnostico): exactitud y brechas por perfil ---
    aciertos = 0
    total = 0
    gaps = {p: [] for p in PERFIL_INDICE}
    lo, hi = d["diag_ini"] + 1, d["diag_fin"]
    for perfil in PERFIL_INDICE:
        for c in range(R):
            k, o, b, V = una_corrida(seed, perfil, c, 0.30, 0.02, d)
            _bs, brecha, _pt = diagnosticar(b, V["con_piso"], ventana=d["ventana_M"], umbral=d["umbral"])
            est = perfil_final(brecha, umbral=d["umbral"], diag_ini=d["diag_ini"], diag_fin=d["diag_fin"])
            aciertos += int(est == perfil)
            total += 1
            gaps[perfil].append(float(np.mean(brecha[lo - 1:hi])))
    out["exactitud_C"] = aciertos / total
    out["gap"] = {p: float(np.mean(gaps[p])) for p in PERFIL_INDICE}
    return out


def ms(vals):
    """Return (mean, standard deviation) of a sequence of numbers."""
    a = np.array(vals, float)
    return a.mean(), a.std()


def main():
    """CLI entry point: run the three experiments over several seeds (from argv,
    default 1..10), print mean +/- sd of the key metrics and whether each
    qualitative finding holds for every seed, and write the multi-seed summary to
    resultados/estabilidad_semillas.csv (read by paper.py)."""
    seeds = [int(s) for s in sys.argv[1:]] or list(range(1, 11))
    d = cfg()
    print(f"Estabilidad sobre semillas {seeds}  (R={d['R']} ejecuciones, T={d['T']} turnos c/u)\n")
    res = {s: metricas_semilla(s, d) for s in seeds}

    def col(getter):
        return [getter(res[s]) for s in seeds]

    print("=== Error |V-k| (media ultimos 50 turnos) — media +/- sd sobre semillas ===")
    for exp, etiqueta in [("A", "A estatico"), ("B", "B dinamico")]:
        print(f"  Exp {etiqueta}:")
        for v in VARIANTES:
            m, s = ms(col(lambda r, v=v, exp=exp: r[f"err_{exp}"][v]))
            print(f"    {v:<14} {m:.4f} +/- {s:.4f}")

    print("\n=== Brier score Exp B — media +/- sd ===")
    for v in VARIANTES:
        m, s = ms(col(lambda r, v=v: r["brier_B"][v]))
        print(f"    {v:<14} {m:.4f} +/- {s:.4f}")

    print("\n=== Exp C: exactitud de clasificacion — media +/- sd ===")
    m, s = ms(col(lambda r: r["exactitud_C"]))
    print(f"    exactitud      {m*100:.1f}% +/- {s*100:.1f}%   (azar 33.3%)")

    print("\n=== Exp C: brecha media por perfil — media +/- sd  (esperado: 0, +0.30, -0.30) ===")
    for p in PERFIL_INDICE:
        m, s = ms(col(lambda r, p=p: r["gap"][p]))
        print(f"    {p:<14} {m:+.3f} +/- {s:.3f}")

    # --- Comprobacion de hallazgos cualitativos en TODAS las semillas ---
    print("\n=== Hallazgos cualitativos: ¿se sostienen en las " + str(len(seeds)) + " semillas? ===")
    h1 = all(res[s]["err_A"]["V_decreciente"] < res[s]["err_A"]["V_constante"] for s in seeds)
    h2 = all(res[s]["err_B"]["V_con_piso"] < res[s]["err_B"]["V_decreciente"]
             and res[s]["err_B"]["V_con_piso"] < res[s]["err_B"]["V_constante"] for s in seeds)
    h3 = all(res[s]["err_B"]["V_decreciente"] > res[s]["err_B"]["V_constante"] for s in seeds)
    h4 = all(res[s]["exactitud_C"] > 0.5 for s in seeds)
    h5 = all(res[s]["gap"]["calibrado"] > 0 for s in seeds)
    h6 = all(res[s]["gap"]["sobreconfiado"] > 0.30 for s in seeds)
    h7 = all(res[s]["gap"]["subconfiado"] > -0.30 for s in seeds)  # menos negativa de lo esperado
    def mark(b): return "SI" if b else "NO"
    print(f"  H1 estatico: 1/t es la mas precisa (< constante) ............ {mark(h1)}")
    print(f"  H2 dinamico: con_piso es la mas precisa de las tres ......... {mark(h2)}")
    print(f"  H3 dinamico: decreciente (1/t) se congela (peor) ............ {mark(h3)}")
    print(f"  H4 diagnostico: exactitud > 50% (>> azar 33.3%) ............. {mark(h4)}")
    print(f"  H5 sesgo: brecha del calibrado desplazada hacia arriba (>0) .. {mark(h5)}")
    print(f"  H6 sesgo: sobreconfiado por encima de +0.30 ................. {mark(h6)}")
    print(f"  H7 sesgo: subconfiado menos negativo que -0.30 ............. {mark(h7)}")
    estables = all([h1, h2, h3, h4, h5, h6, h7])
    print("\n  => Los hallazgos del paper son " +
          ("ESTABLES frente a la semilla." if estables
           else "PARCIALMENTE estables (ver arriba)."))

    # --- Resumen reutilizable (lo lee paper.py para la tabla de robustez) ---
    filas = [
        ("errB_constante", *ms(col(lambda r: r["err_B"]["V_constante"]))),
        ("errB_decreciente", *ms(col(lambda r: r["err_B"]["V_decreciente"]))),
        ("errB_con_piso", *ms(col(lambda r: r["err_B"]["V_con_piso"]))),
        ("exactitud_C", *ms(col(lambda r: r["exactitud_C"]))),
        ("gap_calibrado", *ms(col(lambda r: r["gap"]["calibrado"]))),
        ("gap_sobreconfiado", *ms(col(lambda r: r["gap"]["sobreconfiado"]))),
        ("gap_subconfiado", *ms(col(lambda r: r["gap"]["subconfiado"]))),
    ]
    df = pd.DataFrame(filas, columns=["metrica", "media", "desv_std"])
    df["n_semillas"] = len(seeds)
    df["semillas"] = "-".join(str(s) for s in seeds)
    df["hallazgos_estables"] = int(estables)
    os.makedirs(RESULTADOS_DIR, exist_ok=True)
    ruta = os.path.join(RESULTADOS_DIR, "estabilidad_semillas.csv")
    df.to_csv(ruta, index=False)
    print(f"\n  resumen -> {ruta}")


if __name__ == "__main__":
    main()
