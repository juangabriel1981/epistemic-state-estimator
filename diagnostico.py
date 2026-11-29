"""diagnostico.py — El diagnostico de calibracion.

Ademas de estimar k (en predictor.py), el sistema mide la BRECHA entre la
confianza declarada por el aprendiz (b) y el conocimiento que el estimador
calcula (V), y con ella clasifica el perfil:

    b_suave = media_movil(b, ventana=M)     # suaviza el temblor (rho) de b
    brecha  = b_suave - V                    # lo que dice menos lo que es
    perfil  = sobreconfiado si brecha >  umbral
              subconfiado  si brecha < -umbral
              calibrado    en otro caso

Convencion de origen (ver requerimientos, sec. 4.3-4.4):
  - La brecha (calibracion) en si:                                  [ESTANDAR] (metacognicion)
  - Clasificar el perfil por umbrales sobre la brecha suavizada,
    medida DENTRO del estimador, en vivo:                           [CONSTRUCTO]
  - Separacion estricta de canales (V solo con hechos o, nunca
    con la declaracion b):                                          [CONSTRUCTO]

La V usada aqui es la de la variante con_piso (la que mejor rastrea el blanco
movil), segun el brief sec. 2.3.
"""

from __future__ import annotations

import numpy as np

CALIBRADO = "calibrado"
SOBRECONFIADO = "sobreconfiado"
SUBCONFIADO = "subconfiado"


def media_movil_causal(valores: list[float], ventana: int) -> list[float]:
    """Media movil causal: el valor en t promedia los ultimos `ventana` valores
    hasta t inclusive (al principio promedia los que haya). Causal = no mira el
    futuro, para que el diagnostico sea valido en vivo turno a turno."""
    arr = np.asarray(valores, dtype=float)
    suave: list[float] = []
    for t in range(len(arr)):
        ini = max(0, t - ventana + 1)
        suave.append(float(arr[ini : t + 1].mean()))
    return suave


def clasificar_brecha(brecha: float, umbral: float) -> str:
    """Clasifica una brecha puntual en un perfil, con una zona de tolerancia
    +/- umbral alrededor de 0 para no etiquetar por ruido menor."""
    if brecha > umbral:
        return SOBRECONFIADO
    if brecha < -umbral:
        return SUBCONFIADO
    return CALIBRADO


def diagnosticar(
    historial_b: list[float],
    historial_V: list[float],
    ventana: int = 10,
    umbral: float = 0.15,
) -> tuple[list[float], list[float], list[str]]:
    """Calcula, turno a turno, la confianza suavizada, la brecha y el perfil
    estimado.

    Devuelve (b_suave, brecha, perfil_estimado), tres listas de igual longitud
    que las entradas. perfil_estimado[t] es el juicio del sistema en el turno t.
    """
    if len(historial_b) != len(historial_V):
        raise ValueError("historial_b y historial_V deben tener la misma longitud")

    b_suave = media_movil_causal(historial_b, ventana)
    brecha = [bs - v for bs, v in zip(b_suave, historial_V)]
    perfil = [clasificar_brecha(g, umbral) for g in brecha]
    return b_suave, brecha, perfil


def perfil_final(
    brecha: list[float],
    umbral: float = 0.15,
    diag_ini: int = 10,
    diag_fin: int = 50,
) -> str:
    """Clasifica la corrida usando la brecha MEDIA en una ventana de diagnostico.

    La ventana [diag_ini, diag_fin) (por indice de turno, base 0) salta dos
    artefactos:
      - el arranque: el estimador parte de V=0.5 y la media movil de b se llena
        en los primeros M turnos (transitorio que no refleja el perfil);
      - el final: con eta>0 el conocimiento k sube hacia 1 y la confianza del
        sobreconfiado se satura (clip a 1.0), borrando su brecha. Este 'efecto
        techo' (ver requerimientos, sec. 11) obliga a medir el diagnostico sobre
        los primeros turnos, no sobre el final.

    Promediar la brecha en la ventana es mas robusto que votar etiquetas por
    turno (que son ruidosas)."""
    if not brecha:
        raise ValueError("brecha vacia")
    ini = max(0, diag_ini)
    fin = min(len(brecha), diag_fin) if diag_fin else len(brecha)
    if fin <= ini:  # ventana invalida: usa toda la corrida como respaldo
        ini, fin = 0, len(brecha)
    brecha_media = float(np.mean(brecha[ini:fin]))
    return clasificar_brecha(brecha_media, umbral)


if __name__ == "__main__":
    # Sanity check: un sobreconfiado (b muy por encima de V) debe clasificarse
    # como sobreconfiado; un calibrado (b ~ V) como calibrado.
    V = [0.5] * 20
    b_sobre = [0.85] * 20
    b_cal = [0.52] * 20
    _, brecha_sobre, _ = diagnosticar(b_sobre, V)
    _, brecha_cal, _ = diagnosticar(b_cal, V)
    print("sobreconfiado ->", perfil_final(brecha_sobre, diag_fin=20))
    print("calibrado     ->", perfil_final(brecha_cal, diag_fin=20))
