"""figuras.py — Genera las figuras del paper desde los CSV.

Tres figuras (ver requerimientos, sec. 7 y brief, sec. 7):

  Fig. 1  Convergencia (Exp. A): las 3 variantes y k_real contra el turno.
          k_real es horizontal en 0.70; debe verse como las V llegan a ella.

  Fig. 2  Rastreo + ablacion (Exp. B): k_real sube; las 3 variantes la persiguen.
          decreciente se queda atras (congelada), con_piso la sigue, constante
          oscila. ESTA es la figura central.

  Fig. 3  Diagnostico (Exp. C): matriz de confusion perfil_real vs. estimado y
          curva de brecha media por perfil (separacion entre los tres).

Uso:
    python figuras.py            # genera las tres figuras
    python figuras.py --fig 2    # genera solo una
"""

from __future__ import annotations

import argparse
import glob
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")  # backend sin pantalla: solo escribe PNG
import matplotlib.pyplot as plt  # noqa: E402

RESULTADOS_DIR = "resultados"
DPI = 160

VARIANTES = ["V_constante", "V_decreciente", "V_con_piso"]
ETIQUETA = {
    "V_constante": "constante (alpha fijo)",
    "V_decreciente": "decreciente (1/t)",
    "V_con_piso": "con piso (max(1/t, alpha_min))",
}
COLOR = {
    "V_constante": "tab:orange",
    "V_decreciente": "tab:green",
    "V_con_piso": "tab:blue",
}
PERFILES = ["calibrado", "sobreconfiado", "subconfiado"]


def _leer(experimento: str, perfil: str | None = None) -> pd.DataFrame:
    if perfil:
        patron = os.path.join(RESULTADOS_DIR, f"exp_{experimento}_{perfil}_*.csv")
    else:
        patron = os.path.join(RESULTADOS_DIR, f"exp_{experimento}_*.csv")
    rutas = sorted(glob.glob(patron))
    if not rutas:
        raise FileNotFoundError(f"sin CSV para {experimento}/{perfil}; corra experimento.py")
    return pd.concat([pd.read_csv(r) for r in rutas], ignore_index=True)


def _media_por_turno(df: pd.DataFrame, col: str) -> pd.Series:
    return df.groupby("turno")[col].mean()


def figura_convergencia() -> str:
    """Fig. 1 — Exp. A: convergencia al blanco fijo k=0.70."""
    df = _leer("A", "calibrado")
    fig, ax = plt.subplots(figsize=(7, 4.5))

    k = _media_por_turno(df, "k_real")
    ax.plot(k.index, k.values, "k--", lw=1.5, label="k_real (verdad de terreno)")
    for v in VARIANTES:
        s = _media_por_turno(df, v)
        ax.plot(s.index, s.values, color=COLOR[v], lw=1.3, label=ETIQUETA[v])

    ax.set_title("Fig. 1 — Convergencia al blanco fijo (Exp. A, k=0.70)")
    ax.set_xlabel("turno")
    ax.set_ylabel("conocimiento estimado V / real k")
    ax.set_ylim(0.0, 1.0)
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.3)
    return _guardar(fig, "fig1_convergencia_A.png")


def figura_rastreo() -> str:
    """Fig. 2 — Exp. B: rastreo de un blanco movil (ablacion de la tasa)."""
    df = _leer("B", "calibrado")
    fig, ax = plt.subplots(figsize=(7, 4.5))

    k = _media_por_turno(df, "k_real")
    ax.plot(k.index, k.values, "k--", lw=1.8, label="k_real (blanco movil)")
    for v in VARIANTES:
        s = _media_por_turno(df, v)
        ax.plot(s.index, s.values, color=COLOR[v], lw=1.3, label=ETIQUETA[v])

    ax.set_title("Fig. 2 — Rastreo de un blanco movil y ablacion de la tasa (Exp. B)")
    ax.set_xlabel("turno")
    ax.set_ylabel("conocimiento estimado V / real k")
    ax.set_ylim(0.0, 1.0)
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.3)
    return _guardar(fig, "fig2_rastreo_B.png")


def figura_diagnostico() -> str:
    """Fig. 3 — Exp. C: matriz de confusion + brecha media por perfil."""
    df = _leer("C")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    # Panel izquierdo: matriz de confusion (una fila por corrida).
    por_corrida = df.groupby(["perfil_real", "corrida"]).first().reset_index()
    mc = pd.crosstab(por_corrida["perfil_real"], por_corrida["perfil_estimado"])
    mc = mc.reindex(index=PERFILES, columns=PERFILES, fill_value=0)
    im = ax1.imshow(mc.values, cmap="Blues", aspect="auto")
    ax1.set_xticks(range(len(PERFILES)), [p[:6] for p in PERFILES])
    ax1.set_yticks(range(len(PERFILES)), [p[:6] for p in PERFILES])
    ax1.set_xlabel("perfil estimado")
    ax1.set_ylabel("perfil real")
    ax1.set_title("Fig. 3a — Matriz de confusion (Exp. C)")
    vmax = mc.values.max()
    for i in range(len(PERFILES)):
        for j in range(len(PERFILES)):
            val = mc.values[i, j]
            ax1.text(
                j, i, str(val), ha="center", va="center",
                color="white" if val > vmax / 2 else "black", fontsize=11,
            )
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04, label="n ejecuciones")

    # Panel derecho: brecha media por turno, por perfil, con la zona de tolerancia.
    umbral = 0.15
    ax2.axhspan(-umbral, umbral, color="gray", alpha=0.15, label="zona calibrado (+/-umbral)")
    ax2.axhline(0.0, color="gray", lw=0.8)
    color_perfil = {"calibrado": "tab:blue", "sobreconfiado": "tab:red", "subconfiado": "tab:green"}
    for perfil in PERFILES:
        sub = df[df["perfil_real"] == perfil]
        g = _media_por_turno(sub, "brecha")
        ax2.plot(g.index, g.values, color=color_perfil[perfil], lw=1.3, label=perfil)
    ax2.axvspan(10, 50, color="gold", alpha=0.12, label="ventana de diagnostico")
    ax2.set_title("Fig. 3b — Brecha media por perfil (Exp. C)")
    ax2.set_xlabel("turno")
    ax2.set_ylabel("brecha = b_suave - V")
    ax2.legend(loc="upper right", fontsize=8)
    ax2.grid(alpha=0.3)

    return _guardar(fig, "fig3_diagnostico_C.png")


def _guardar(fig, nombre: str) -> str:
    os.makedirs(RESULTADOS_DIR, exist_ok=True)
    ruta = os.path.join(RESULTADOS_DIR, nombre)
    fig.tight_layout()
    fig.savefig(ruta, dpi=DPI)
    plt.close(fig)
    print(f"figura -> {ruta}")
    return ruta


def main() -> None:
    """CLI entry point: generate the paper figures from the CSVs in resultados/.
    With --fig N generates only figure N (1, 2 or 3); otherwise all three."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fig", type=int, choices=[1, 2, 3], default=None,
                        help="genera solo una figura (1, 2 o 3)")
    args = parser.parse_args()

    generadores = {1: figura_convergencia, 2: figura_rastreo, 3: figura_diagnostico}
    objetivos = [args.fig] if args.fig else [1, 2, 3]
    for n in objetivos:
        generadores[n]()


if __name__ == "__main__":
    main()
