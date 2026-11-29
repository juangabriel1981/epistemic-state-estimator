"""sensibilidad.py — Analisis de sensibilidad (opcional, ver requerimientos sec. 6).

Barre los hiperparametros alpha (tasa constante / piso) y eta (velocidad de
aprendizaje del aprendiz) y reporta como cambian el error final de estimacion y
la velocidad de convergencia. Esto eleva el proyecto de 'corri un script' a
'caracterice el comportamiento del estimador'.

Produce un CSV (resultados/sensibilidad.csv) y dos figuras PNG.

Uso:
    python sensibilidad.py
"""

from __future__ import annotations

import os

import matplotlib
import numpy as np
import pandas as pd

from aprendiz import simular_aprendiz
from predictor import estimar, tasa_con_piso, tasa_constante

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RESULTADOS_DIR = "resultados"
DPI = 160

T = 200
R = 30
SEED = 42
RHO = 0.05
ULTIMOS = 50  # ventana final para el error de convergencia
UMBRAL_CONV = 0.05  # |V-k| bajo el cual se considera 'convergido'


def _error_final_y_convergencia(
    k0: float, eta: float, regla, perfil: str = "calibrado"
) -> tuple[float, float]:
    """Promedia sobre R corridas: error final |V-k| (ultimos ULTIMOS turnos) y
    turno de convergencia (primer turno con error suavizado < UMBRAL_CONV)."""
    errores_finales = []
    turnos_conv = []
    for c in range(R):
        rng = np.random.default_rng([SEED, 0, c])
        turnos = simular_aprendiz(k0=k0, eta=eta, perfil=perfil, T=T, rng=rng, rho=RHO)
        k = np.array([t.k_real for t in turnos])
        o = [t.o for t in turnos]
        V = np.array(estimar(o, regla))
        err = np.abs(V - k)
        errores_finales.append(err[-ULTIMOS:].mean())
        # convergencia: primer turno donde el error movil (ventana 20) baja del umbral
        movil = pd.Series(err).rolling(20, min_periods=1).mean().to_numpy()
        bajo = np.where(movil < UMBRAL_CONV)[0]
        turnos_conv.append(int(bajo[0]) + 1 if len(bajo) else T)
    return float(np.mean(errores_finales)), float(np.mean(turnos_conv))


def barrido() -> pd.DataFrame:
    """Sweep the hyperparameters alpha and eta and report their effect.

    Output: a DataFrame with one row per swept value, with columns 'barrido'
    (which parameter), 'valor', 'variante', 'error_final' and 'turno_convergencia'."""
    alphas = [0.05, 0.10, 0.20, 0.40, 0.60]
    etas = [0.0, 0.005, 0.01, 0.02, 0.04]
    filas = []

    # Barrido de alpha (tasa constante) sobre un blanco movil fijo (eta=0.02).
    for a in alphas:
        err, conv = _error_final_y_convergencia(
            k0=0.30, eta=0.02, regla=tasa_constante(a)
        )
        filas.append({"barrido": "alpha", "valor": a, "variante": "constante",
                      "error_final": err, "turno_convergencia": conv})

    # Barrido de eta (velocidad del blanco) con la variante con_piso (alpha_min=0.05).
    for e in etas:
        err, conv = _error_final_y_convergencia(
            k0=0.30, eta=e, regla=tasa_con_piso(0.05)
        )
        filas.append({"barrido": "eta", "valor": e, "variante": "con_piso",
                      "error_final": err, "turno_convergencia": conv})

    return pd.DataFrame(filas)


def figuras(df: pd.DataFrame) -> None:
    """Render the two sensitivity figures (alpha sweep and eta sweep) as PNGs in
    resultados/. Input: `df`, the DataFrame returned by barrido(). No return."""
    os.makedirs(RESULTADOS_DIR, exist_ok=True)

    da = df[df["barrido"] == "alpha"]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.plot(da["valor"], da["error_final"], "o-", color="tab:orange")
    ax.set_title("Sensibilidad a alpha (tasa constante, blanco movil eta=0.02)")
    ax.set_xlabel("alpha (tasa de aprendizaje del estimador)")
    ax.set_ylabel(f"error final |V-k| (ultimos {ULTIMOS} turnos)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTADOS_DIR, "fig4_sensibilidad_alpha.png"), dpi=DPI)
    plt.close(fig)
    print("figura -> resultados/fig4_sensibilidad_alpha.png")

    de = df[df["barrido"] == "eta"]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.plot(de["valor"], de["error_final"], "o-", color="tab:blue")
    ax.set_title("Sensibilidad a eta (variante con_piso)")
    ax.set_xlabel("eta (velocidad del blanco movil)")
    ax.set_ylabel(f"error final |V-k| (ultimos {ULTIMOS} turnos)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTADOS_DIR, "fig5_sensibilidad_eta.png"), dpi=DPI)
    plt.close(fig)
    print("figura -> resultados/fig5_sensibilidad_eta.png")


def main() -> None:
    """Run the alpha/eta sweep, print and save resultados/sensibilidad.csv, and
    render the two sensitivity figures."""
    df = barrido()
    os.makedirs(RESULTADOS_DIR, exist_ok=True)
    ruta = os.path.join(RESULTADOS_DIR, "sensibilidad.csv")
    df.to_csv(ruta, index=False)
    print(f"datos -> {ruta}")
    print(df.to_string(index=False))
    figuras(df)


if __name__ == "__main__":
    main()
