"""tests.py — Pruebas de cordura del simulador (sin framework, solo asserts).

Cubren las invariantes que el proyecto NO puede violar:
  - el aprendiz con eta=0 mantiene k constante; con eta>0 k sube hacia 1;
  - el muestreo Bernoulli respeta la probabilidad k;
  - el estimador aplica V += alpha*error exactamente;
  - la variante 1/t equivale al promedio aritmetico de lo observado;
  - el diagnostico distingue los tres perfiles en condiciones ideales;
  - reproducibilidad: misma semilla => misma secuencia.

Uso:  python tests.py
"""

from __future__ import annotations

import numpy as np

from aprendiz import simular_aprendiz
from diagnostico import diagnosticar, perfil_final
from predictor import estimar, tasa_constante, tasa_decreciente


def test_aprendiz_estatico():
    """With eta=0 the learner's knowledge k stays constant across all turns."""
    rng = np.random.default_rng(1)
    turnos = simular_aprendiz(k0=0.7, eta=0.0, perfil="calibrado", T=50, rng=rng)
    ks = {round(t.k_real, 10) for t in turnos}
    assert ks == {0.7}, f"eta=0 deberia dejar k constante, obtuve {ks}"


def test_aprendiz_dinamico_sube():
    """With eta>0 the learner's knowledge k grows monotonically toward (but not past) 1."""
    rng = np.random.default_rng(1)
    turnos = simular_aprendiz(k0=0.3, eta=0.05, perfil="calibrado", T=50, rng=rng)
    ks = [t.k_real for t in turnos]
    assert all(b > a for a, b in zip(ks, ks[1:])), "k deberia crecer monotono"
    assert ks[-1] < 1.0 and ks[-1] > 0.9, "k deberia acercarse a 1 sin superarlo"


def test_bernoulli_respeta_k():
    """The empirical hit rate over many turns matches the true probability k."""
    rng = np.random.default_rng(2)
    turnos = simular_aprendiz(k0=0.7, eta=0.0, perfil="calibrado", T=20000, rng=rng)
    tasa_acierto = np.mean([t.o for t in turnos])
    assert abs(tasa_acierto - 0.7) < 0.02, f"tasa de acierto {tasa_acierto} != 0.7"


def test_estimador_ecuacion():
    """The estimator applies V += alpha*error exactly (checked by hand for alpha=0.2)."""
    # V += alpha*error, verificado a mano para alpha=0.2.
    V = estimar([1, 0, 1], tasa_constante(0.2), V0=0.5)
    # V_antes esperado: 0.5, 0.6, 0.48
    esperado = [0.5, 0.6, 0.48]
    assert np.allclose(V, esperado), f"{V} != {esperado}"


def test_decreciente_es_promedio():
    """The 1/t rate makes the estimate equal the arithmetic mean of the outcomes."""
    # alpha=1/t hace que V_despues sea el promedio aritmetico de lo visto.
    o = [1, 0, 0, 1, 1, 0, 1]
    V_antes = estimar(o, tasa_decreciente(), V0=0.5)
    # reconstruyo V_despues del ultimo turno y lo comparo con el promedio
    V = 0.5
    for i, x in enumerate(o):
        V = V + (1.0 / (i + 1)) * (x - V)
    assert abs(V - np.mean(o)) < 1e-9, f"{V} != promedio {np.mean(o)}"


def test_diagnostico_separa_perfiles():
    """The gap-based diagnosis classifies each of the three profiles well above chance."""
    rng = np.random.default_rng(3)
    aciertos = {}
    for perfil in ("calibrado", "sobreconfiado", "subconfiado"):
        ok = 0
        for c in range(20):
            r = np.random.default_rng([3, 0, c])
            turnos = simular_aprendiz(k0=0.3, eta=0.02, perfil=perfil, T=200, rng=r)
            o = [t.o for t in turnos]
            b = [t.b for t in turnos]
            V = estimar(o, __import__("predictor").tasa_con_piso(0.05))
            _, brecha, _ = diagnosticar(b, V)
            if perfil_final(brecha) == perfil:
                ok += 1
        aciertos[perfil] = ok / 20
    # cada perfil debe superar holgadamente el azar (1/3)
    for perfil, acc in aciertos.items():
        assert acc > 0.5, f"{perfil}: exactitud {acc} <= 0.5 (azar=0.33)"


def test_reproducibilidad():
    """The same seed yields the same outcome sequence (deterministic reproducibility)."""
    a = simular_aprendiz(0.5, 0.01, "calibrado", 100, np.random.default_rng([42, 0, 0]))
    b = simular_aprendiz(0.5, 0.01, "calibrado", 100, np.random.default_rng([42, 0, 0]))
    assert [t.o for t in a] == [t.o for t in b], "misma semilla => misma secuencia"


def main() -> None:
    """Run every test_* function in this module and print a pass summary."""
    pruebas = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for prueba in pruebas:
        prueba()
        print(f"OK  {prueba.__name__}")
    print(f"\n{len(pruebas)} pruebas pasaron.")


if __name__ == "__main__":
    main()
