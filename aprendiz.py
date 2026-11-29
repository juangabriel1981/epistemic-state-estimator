"""aprendiz.py — El aprendiz sintético (el títere).

Genera, turno a turno, tres cantidades con estado de terreno conocido:
    k_real : conocimiento verdadero (probabilidad de acierto), en [0, 1]
    o      : resultado de la sonda (1 acierto, 0 fallo), muestreado Bernoulli(k)
    b      : confianza declarada, en [0, 1]

El aprendiz NO razona ni decide: el experimentador fija todas sus reglas, por
eso su estado de terreno es completamente conocido y sirve de verdad de terreno
contra la cual se mide el estimador (predictor.py).

Convención de origen (ver requerimientos, sec. 4.4):
  - Regla de aprendizaje k = k + eta*(1-k): Rescorla-Wagner (1972) con meta=1.  [ESTANDAR]
  - Muestreo o ~ Bernoulli(k):                                                  [ESTANDAR]
  - Confianza b = k + delta_perfil + ruido:                                     [CONSTRUCTO]
  - Los tres perfiles como corrimiento fijo de calibracion:                     [CONSTRUCTO]
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# delta_perfil es una DISTANCIA fija que se suma cada turno (no un valor
# declarado fijo). Asi el sobreconfiado sigue siendo sobreconfiado a cualquier
# nivel de conocimiento, igual que las personas (ver requerimientos, sec. 4.1).
DELTA_PERFIL: dict[str, float] = {
    "calibrado": 0.0,
    "sobreconfiado": +0.30,
    "subconfiado": -0.30,
}


@dataclass(frozen=True)
class TurnoAprendiz:
    """Estado de terreno de un turno: lo que el aprendiz realmente es y hace."""

    k_real: float  # conocimiento verdadero ANTES de responder este turno
    o: int  # resultado de la sonda (1 acierto, 0 fallo)
    b: float  # confianza declarada


def perfil_valido(perfil: str) -> bool:
    """Return True if `perfil` is one of the known calibration profiles
    ('calibrado', 'sobreconfiado', 'subconfiado'); False otherwise."""
    return perfil in DELTA_PERFIL


def simular_aprendiz(
    k0: float,
    eta: float,
    perfil: str,
    T: int,
    rng: np.random.Generator,
    rho: float = 0.05,
) -> list[TurnoAprendiz]:
    """Simula T turnos de un aprendiz sintetico.

    Parametros
    ----------
    k0    : conocimiento inicial en [0, 1].
    eta   : tasa de aprendizaje del aprendiz. eta=0 => k estatico (blanco fijo);
            eta>0 => k sube hacia 1 (blanco movil).
    perfil: 'calibrado' | 'sobreconfiado' | 'subconfiado'.
    T     : numero de turnos.
    rng   : generador de numeros aleatorios con semilla fija (reproducibilidad).
    rho   : amplitud del ruido uniforme de la confianza declarada.

    Devuelve una lista de T objetos TurnoAprendiz. Cada k_real registrado es el
    conocimiento ANTES de responder (el valor con el que se muestreo o).
    """
    if not perfil_valido(perfil):
        raise ValueError(
            f"perfil desconocido: {perfil!r}; use uno de {list(DELTA_PERFIL)}"
        )
    if not 0.0 <= k0 <= 1.0:
        raise ValueError(f"k0 fuera de [0,1]: {k0}")

    delta = DELTA_PERFIL[perfil]
    k = float(k0)
    turnos: list[TurnoAprendiz] = []

    for _ in range(T):
        # 1) Aprende: el conocimiento sube hacia 1 (Rescorla-Wagner, meta=1).
        #    (1 - k) es 'lo que le falta para dominar'; sube una fraccion eta.
        k = k + eta * (1.0 - k)

        # 2) Responde: la naturaleza extrae el resultado. Muestreo Bernoulli(k).
        #    'Con reposicion': cada turno es un sorteo fresco contra k.
        o = 1 if rng.random() < k else 0

        # 3) Declara su confianza: conocimiento real + corrimiento de perfil +
        #    un temblorcito al azar, acotado a [0, 1] (clip => efecto techo).
        b = float(np.clip(k + delta + rng.uniform(-rho, rho), 0.0, 1.0))

        turnos.append(TurnoAprendiz(k_real=k, o=o, b=b))

    return turnos


if __name__ == "__main__":
    # Test rapido (ver brief, paso 1): eta=0 => k constante; eta>0 => k sube.
    rng = np.random.default_rng(0)

    estatico = simular_aprendiz(k0=0.7, eta=0.0, perfil="calibrado", T=5, rng=rng)
    ks = [round(t.k_real, 4) for t in estatico]
    print("eta=0  k_real:", ks, "=> constante en 0.7" if len(set(ks)) == 1 else "")

    dinamico = simular_aprendiz(k0=0.3, eta=0.02, perfil="calibrado", T=5, rng=rng)
    ks = [round(t.k_real, 4) for t in dinamico]
    creciente = all(b > a for a, b in zip(ks, ks[1:]))
    print("eta>0  k_real:", ks, "=> sube hacia 1" if creciente else "")
