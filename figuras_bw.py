"""figuras_bw.py - The three figures of the paper, legible in black and white.

Design choices (Springer proceedings guidelines):
  - drawn at the final printed width (12.2 cm), so lettering is >= 7 pt on paper;
  - no title inside the figure (the caption carries it);
  - every curve has its own line style AND marker shape, so the figure does not
    depend on colour;
  - no transparency, vector output (PDF) plus a PNG preview.

The value plotted for turn t is the belief held before observing the outcome of
turn t, exactly as stored by experimento.py.

Run from this directory after `python experimento.py --all`:
    python figuras_bw.py          # writes figuras/fig{1,2,3}_*.pdf and .png
"""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

RESULTADOS_DIR = "resultados"
OUT_DIR = "figuras"
ANCHO = 4.80  # inches = 12.2 cm, the LNCS text width

plt.rcParams.update({
    "font.family": "serif", "mathtext.fontset": "cm",
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.linewidth": 0.6, "lines.linewidth": 1.1,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})

REGLAS = {  # column -> (label, colour, line style, marker, first marker)
    "V_con_piso": (r"floor  $\alpha_t=\max(1/t,\,0.05)$", "#1f77b4", "-", "s", 4),
    "V_constante": (r"constant  $\alpha_t=0.20$", "#d95f02", ":", "o", 10),
    "V_decreciente": (r"decreasing  $\alpha_t=1/t$", "#2ca02c", "-.", "^", 16),
}
PERFILES = {  # profile -> (label, colour, line style, marker, first marker)
    "sobreconfiado": ("overconfident", "#d62728", "--", "^", 4),
    "calibrado": ("calibrated", "#1f77b4", "-", "o", 10),
    "subconfiado": ("underconfident", "#2ca02c", "-.", "s", 16),
}
DELTA = {"calibrado": 0.0, "sobreconfiado": 0.30, "subconfiado": -0.30}


def _leer(nombre: str) -> pd.DataFrame:
    return pd.read_csv(os.path.join(RESULTADOS_DIR, f"{nombre}_42.csv"))


def _curva(ax, x, y, etiqueta, color, ls, marker, inicio):
    ax.plot(x, y, color=color, ls=ls, marker=marker, markevery=(inicio, 18),
            ms=3.8, markerfacecolor="white", markeredgecolor=color,
            markeredgewidth=0.9, label=etiqueta, zorder=3)


def _ejes(ax, ylabel):
    ax.set_xlabel("turn $t$")
    ax.set_ylabel(ylabel)
    ax.set_xlim(0, 200)
    ax.grid(True, color="0.88", lw=0.5)
    ax.set_axisbelow(True)


def _guardar(fig, nombre):
    os.makedirs(OUT_DIR, exist_ok=True)
    fig.tight_layout(pad=0.3)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, f"{nombre}.{ext}"), dpi=600)
    plt.close(fig)
    print("figure ->", os.path.join(OUT_DIR, nombre + ".pdf"))


def figura_tasas(nombre_csv, etiqueta_k, salida, loc):
    df = _leer(nombre_csv).groupby("turno").mean(numeric_only=True)
    fig, ax = plt.subplots(figsize=(ANCHO, 2.85))
    ax.plot(df.index, df["k_real"], color="black", ls="--", lw=1.5, label=etiqueta_k, zorder=4)
    for col, estilo in REGLAS.items():
        _curva(ax, df.index, df[col], *estilo)
    _ejes(ax, "true knowledge $k_t$ / estimate")
    ax.set_ylim(0.0, 1.0)
    ax.legend(loc=loc, frameon=True, framealpha=1.0, edgecolor="0.6")
    _guardar(fig, salida)


def figura_brecha():
    fig, ax = plt.subplots(figsize=(ANCHO, 3.35))
    ax.axhspan(-0.15, 0.15, color="#e6e6e6", zorder=0, label=r"tolerance band $\pm\tau$")
    ax.axvspan(10.5, 50.5, facecolor="none", edgecolor="0.45", hatch="////", lw=0.0,
               zorder=1, label="diagnostic window (turns 11-50)")
    for perfil, estilo in PERFILES.items():
        g = _leer(f"exp_C_{perfil}").groupby("turno")["brecha"].mean()
        _curva(ax, g.index, g.values, *estilo)
        ax.plot([10.5, 50.5], [DELTA[perfil]] * 2, color="black", lw=1.6, zorder=2,
                label="nominal level (profile offset)" if perfil == "sobreconfiado" else None)
    _ejes(ax, r"gap $g_t$ (smoothed confidence $-$ estimate)")
    ax.set_ylim(-0.55, 0.55)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=2, frameon=False,
              columnspacing=1.5, handlelength=2.4)
    _guardar(fig, "fig3_gap_C")


def main() -> None:
    figura_tasas("exp_A_calibrado", "true knowledge $k=0.70$", "fig1_convergence_A", "lower right")
    figura_tasas("exp_B_calibrado", "true knowledge $k_t$ (rising)", "fig2_tracking_B", "lower right")
    figura_brecha()


if __name__ == "__main__":
    main()
