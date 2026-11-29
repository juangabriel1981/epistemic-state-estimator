"""predictor.py — El estimador (lo que se verifica), en tres variantes de tasa.

El estimador observa SOLO el resultado o de cada turno (acierto/fallo). NO conoce
k, ni eta, ni el perfil. Arranca en V=0.5 y mueve V hacia cada resultado visto:

    error = o - V          # sorpresa: lo que paso menos lo que esperaba
    V     = V + alpha*error

Es la MISMA plantilla Rescorla-Wagner del aprendiz, pero con la meta puesta en el
resultado observado o (en vez de en 1). Mismo motor, dos metas.  [ESTANDAR]

Las tres variantes se diferencian SOLO en la regla de la tasa alpha. Compararlas
es el estudio de ablacion (el corazon cientifico del proyecto). Agruparlas en
'tres variantes para una ablacion' es ANDAMIAJE; las reglas en si son ESTANDAR
(Sutton & Barto, 2018).

Regla de oro (no negociable): V se actualiza SOLO con o, jamas con la confianza b.
"""

from __future__ import annotations

from typing import Callable

# Una regla de tasa es una funcion del numero de turno t (t empieza en 1) que
# devuelve el alpha de ese turno.
ReglaTasa = Callable[[int], float]


def tasa_constante(alpha_fijo: float) -> ReglaTasa:
    """alpha fijo. Reacciona siempre; nunca se calma. Bueno para blanco movil,
    ruidoso (tiembla) en blanco fijo. = Rescorla-Wagner para no-estacionariedad."""

    def regla(t: int) -> float:
        """Return the constant learning rate `alpha_fijo` for turn t."""
        return alpha_fijo

    return regla


def tasa_decreciente() -> ReglaTasa:
    """alpha = 1/t. Equivale al promedio aritmetico de todo lo visto
    (metodo 'sample-average', Sutton & Barto). Clava el blanco fijo pero se
    congela ante el cambio."""

    def regla(t: int) -> float:
        """Return the decreasing learning rate 1/t for turn t (t starts at 1)."""
        return 1.0 / t

    return regla


def tasa_con_piso(alpha_min: float) -> ReglaTasa:
    """alpha = max(1/t, alpha_min). Se calma pero conserva un minimo de reaccion.
    Rastrea el blanco movil sin temblar de mas (idea estandar de 'forgetting
    factor' / ruido de proceso para no-estacionariedad)."""

    def regla(t: int) -> float:
        """Return the floored learning rate max(1/t, alpha_min) for turn t."""
        return max(1.0 / t, alpha_min)

    return regla


def estimar(resultados: list[int], regla_tasa: ReglaTasa, V0: float = 0.5) -> list[float]:
    """Aplica el estimador por error de prediccion sobre una secuencia de o.

    Una sola funcion para las tres variantes: la regla de tasa entra como
    parametro (estrategia), no como tres copias de codigo.

    Devuelve V_antes[t]: la estimacion ANTES de observar el resultado del turno t.
    Esta convencion (V antes de ver o) es la que el Brier score necesita para ser
    una prediccion honesta del resultado de ese turno.
    """
    V = float(V0)
    historial_V_antes: list[float] = []
    for i, o in enumerate(resultados):
        t = i + 1  # el turno empieza en 1 (para que 1/t este definido)
        historial_V_antes.append(V)  # V ANTES de ver o (lo que predijo)
        error = o - V
        V = V + regla_tasa(t) * error
    return historial_V_antes


def construir_reglas(
    alpha_fijo: float, alpha_min: float
) -> dict[str, ReglaTasa]:
    """Devuelve las tres reglas de tasa nombradas, listas para correr en paralelo
    sobre la misma secuencia de o (mismo aprendiz, tres estimadores)."""
    return {
        "constante": tasa_constante(alpha_fijo),
        "decreciente": tasa_decreciente(),
        "con_piso": tasa_con_piso(alpha_min),
    }


if __name__ == "__main__":
    # Test (ver brief, paso 2): imprimir una corrida corta turno a turno y
    # verificar a mano que V += alpha*error en cada fila.
    resultados = [1, 0, 1, 1, 0]
    alpha = 0.20
    regla = tasa_constante(alpha)
    V = 0.5
    print(f"{'t':>2} {'o':>2} {'V_antes':>9} {'alpha':>6} {'error':>7} {'V_desp':>8}")
    for i, o in enumerate(resultados):
        t = i + 1
        V_antes = V
        error = o - V
        V = V + regla(t) * error
        print(f"{t:>2} {o:>2} {V_antes:>9.4f} {alpha:>6.2f} {error:>7.4f} {V:>8.4f}")
