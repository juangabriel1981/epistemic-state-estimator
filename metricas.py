"""metricas.py — Calcula las metricas del proyecto desde los CSV crudos.

Tres resultados (ver requerimientos, sec. 7):

  - Error de estimacion: |V - k_real| por turno, promediado sobre los ultimos 50
    turnos y sobre las R corridas, por variante. Medida directa de convergencia.

  - Brier score: mean((V_antes - o)^2), reportado SIEMPRE junto a sus dos
    referencias obligatorias:
        apostador bobo (0.5 fijo): mean((0.5 - o)^2) ~ 0.25
        oraculo (conoce k):        mean((k_real - o)^2) ~ k(1-k) en promedio
    El estimador debe quedar ENTRE ambas.

  - Exactitud de clasificacion: % de corridas donde perfil_estimado == perfil_real
    (linea base de azar = 1/3).

Uso:
    python metricas.py --config A
    python metricas.py --all
"""

from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import pandas as pd

from diagnostico import perfil_final

RESULTADOS_DIR = "resultados"
VARIANTES = ["V_constante", "V_decreciente", "V_con_piso"]
ULTIMOS = 50  # ventana final para el error de convergencia

# Ventana de diagnostico por defecto (turnos), consistente con config.yaml.
DIAG_INI, DIAG_FIN = 10, 50
# Ventanas a barrer para demostrar robustez de la clasificacion.
VENTANAS_BARRIDO = [(10, 40), (10, 50), (10, 60), (20, 60), (15, 55)]


def csvs_de(experimento: str) -> list[str]:
    """Return the sorted list of CSV paths for an experiment.

    Input: `experimento`, the experiment letter ('A', 'B' or 'C').
    Output: sorted list of matching 'resultados/exp_<exp>_*.csv' paths."""
    patron = os.path.join(RESULTADOS_DIR, f"exp_{experimento}_*.csv")
    return sorted(glob.glob(patron))


def error_estimacion(df: pd.DataFrame) -> dict[str, float]:
    """|V - k_real| en los ultimos ULTIMOS turnos, promediado sobre corridas."""
    T = df["turno"].max()
    cola = df[df["turno"] > T - ULTIMOS]
    return {v: float((cola[v] - cola["k_real"]).abs().mean()) for v in VARIANTES}


def brier_scores(df: pd.DataFrame) -> dict[str, float]:
    """Brier del estimador (por variante) y sus dos referencias."""
    o = df["o"].to_numpy(dtype=float)
    out: dict[str, float] = {}
    for v in VARIANTES:
        out[v] = float(np.mean((df[v].to_numpy(dtype=float) - o) ** 2))
    out["ref_apostador_bobo"] = float(np.mean((0.5 - o) ** 2))
    out["ref_oraculo"] = float(np.mean((df["k_real"].to_numpy(dtype=float) - o) ** 2))
    return out


def exactitud_clasificacion(df: pd.DataFrame) -> float:
    """% de corridas donde el perfil estimado coincide con el real.

    Se agrupa por (perfil_real, corrida) y no solo por corrida: en el Exp. C los
    tres perfiles comparten los indices de corrida 0..R-1, asi que agrupar solo
    por 'corrida' colapsaria los tres en uno y mediria un unico perfil."""
    por_corrida = df.groupby(["perfil_real", "corrida"]).first().reset_index()
    aciertos = (por_corrida["perfil_estimado"] == por_corrida["perfil_real"]).mean()
    return float(aciertos)


def brecha_media_ventana(
    df: pd.DataFrame, diag_ini: int = DIAG_INI, diag_fin: int = DIAG_FIN
) -> dict[str, float]:
    """Brecha media (b_suave - V) en la ventana de diagnostico, por perfil real.

    La ventana se define como en diagnostico.perfil_final: indices [diag_ini,
    diag_fin) del historial, equivalentes a los turnos [diag_ini+1, diag_fin].
    Si la brecha estuviera bien medida, deberia valer ~0 para el calibrado,
    ~+0.30 para el sobreconfiado y ~-0.30 para el subconfiado."""
    lo, hi = diag_ini + 1, diag_fin
    out: dict[str, float] = {}
    for perfil, sub in df.groupby("perfil_real"):
        v = sub[(sub["turno"] >= lo) & (sub["turno"] <= hi)]
        out[str(perfil)] = float(v["brecha"].mean())
    return out


def exactitud_para_ventana(df: pd.DataFrame, diag_ini: int, diag_fin: int) -> tuple[int, int]:
    """Reclasifica cada corrida con una ventana dada (a partir de la columna
    'brecha' ya registrada) y devuelve (aciertos, total). No re-corre nada: solo
    reaplica la regla de clasificacion con otra ventana."""
    ok = total = 0
    for (perfil_real, _corrida), g in df.groupby(["perfil_real", "corrida"]):
        brecha = g.sort_values("turno")["brecha"].tolist()
        est = perfil_final(brecha, umbral=0.15, diag_ini=diag_ini, diag_fin=diag_fin)
        ok += int(est == perfil_real)
        total += 1
    return ok, total


def barrido_ventanas(
    df: pd.DataFrame, ventanas=VENTANAS_BARRIDO, escribir: bool = True
) -> pd.DataFrame:
    """Calcula la exactitud global de clasificacion para varias ventanas de
    diagnostico (robustez a la eleccion de ventana, frente a p-hacking)."""
    filas = []
    for ini, fin in ventanas:
        ok, total = exactitud_para_ventana(df, ini, fin)
        filas.append({
            "ventana_ini": ini,
            "ventana_fin": fin,
            "aciertos": ok,
            "total": total,
            "exactitud": ok / total,
        })
    tabla = pd.DataFrame(filas)
    if escribir:
        os.makedirs(RESULTADOS_DIR, exist_ok=True)
        ruta = os.path.join(RESULTADOS_DIR, "sensibilidad_ventana.csv")
        tabla.to_csv(ruta, index=False)
        print(f"  barrido de ventana -> {ruta}")
    return tabla


def reportar_experimento(experimento: str) -> dict:
    """Load an experiment's CSVs, print its metrics and return them.

    Input: `experimento`, the experiment letter ('A', 'B' or 'C').
    Prints error |V-k|, Brier scores (with references), classification accuracy
    and, for the multi-profile experiment, the confusion matrix, per-profile mean
    gaps and the diagnosis-window sweep (also written to a CSV).
    Output: a dict with keys 'error', 'brier', 'exactitud' and, for the
    multi-profile case, 'brechas' and 'barrido_ventana'."""
    rutas = csvs_de(experimento)
    if not rutas:
        raise FileNotFoundError(
            f"no hay CSV para experimento {experimento}; corra experimento.py primero"
        )
    df = pd.concat([pd.read_csv(r) for r in rutas], ignore_index=True)

    print(f"\n===== Experimento {experimento} "
          f"({df['perfil_real'].nunique()} perfil(es), "
          f"{df['corrida'].nunique()} corridas/perfil) =====")

    # --- Error de estimacion (convergencia) ---
    print(f"\n  Error |V - k_real|  (media ultimos {ULTIMOS} turnos):")
    err = error_estimacion(df)
    for v in VARIANTES:
        print(f"    {v:<16} {err[v]:.4f}")

    # --- Brier score con referencias ---
    print("\n  Brier score = mean((V_antes - o)^2):")
    br = brier_scores(df)
    for v in VARIANTES:
        print(f"    {v:<16} {br[v]:.4f}")
    print(f"    {'-- referencias':<16}")
    print(f"    {'apostador_bobo':<16} {br['ref_apostador_bobo']:.4f}  (~0.25)")
    print(f"    {'oraculo':<16} {br['ref_oraculo']:.4f}  (piso ~ k(1-k))")
    entre = all(
        br["ref_oraculo"] <= br[v] <= br["ref_apostador_bobo"] + 1e-9
        for v in VARIANTES
    )
    print(f"    => estimadores entre oraculo y apostador bobo: "
          f"{'SI' if entre else 'NO'}")

    # --- Exactitud de clasificacion ---
    exact = exactitud_clasificacion(df)
    print(f"\n  Exactitud de clasificacion de perfil: {exact:.1%}  "
          f"(linea base azar = 33.3%)")

    # Matriz de confusion (util sobre todo en C)
    por_corrida = df.groupby(["perfil_real", "corrida"]).first().reset_index()
    resultado = {"error": err, "brier": br, "exactitud": exact}
    if por_corrida["perfil_real"].nunique() > 1:
        print("\n  Matriz de confusion (filas=real, columnas=estimado):")
        mc = pd.crosstab(
            por_corrida["perfil_real"], por_corrida["perfil_estimado"]
        )
        print("    " + mc.to_string().replace("\n", "\n    "))

        # Brecha media por perfil en la ventana de diagnostico: revela el sesgo
        # sistematico de sobre-diagnostico (la brecha esta corrida hacia arriba
        # en los tres perfiles porque el estimador rezaga a un k creciente).
        print(f"\n  Brecha media en la ventana de diagnostico (turnos "
              f"{DIAG_INI + 1}..{DIAG_FIN}):")
        gaps = brecha_media_ventana(df)
        esperado = {"calibrado": 0.0, "sobreconfiado": +0.30, "subconfiado": -0.30}
        for perfil in ("calibrado", "sobreconfiado", "subconfiado"):
            print(f"    {perfil:<14} {gaps[perfil]:+.3f}  (esperado {esperado[perfil]:+.2f})")

        # Robustez de la clasificacion a la eleccion de ventana.
        print("\n  Exactitud de clasificacion por ventana de diagnostico:")
        tabla = barrido_ventanas(df)
        for _, fila in tabla.iterrows():
            print(f"    [{int(fila.ventana_ini)},{int(fila.ventana_fin)}]  "
                  f"{fila.exactitud:.1%}  ({int(fila.aciertos)}/{int(fila.total)})")
        resultado["brechas"] = gaps
        resultado["barrido_ventana"] = tabla

    return resultado


def main() -> None:
    """CLI entry point: parse --config <A|B|C> or --all and print (and, for
    the diagnosis experiment, write) the metrics for the requested experiment(s)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None, help="experimento (A, B o C)")
    parser.add_argument("--all", action="store_true", help="todos los experimentos")
    args = parser.parse_args()

    if args.all:
        objetivos = ["A", "B", "C"]
    elif args.config:
        objetivos = [args.config]
    else:
        parser.error("indique --config <A|B|C> o --all")

    for exp in objetivos:
        reportar_experimento(exp)


if __name__ == "__main__":
    main()
