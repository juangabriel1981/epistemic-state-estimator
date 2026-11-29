"""experimento.py — Orquesta las corridas y escribe los CSV crudos.

Lee config.yaml, corre T turnos x R corridas para el experimento pedido, calcula
las tres variantes del estimador en paralelo sobre la MISMA secuencia de o, anade
el diagnostico de calibracion y escribe un CSV por configuracion.

Uso:
    python experimento.py --config A          # corre el experimento A
    python experimento.py --config C          # corre C (sus 3 perfiles)
    python experimento.py --all               # corre A, B y C

Reproducibilidad absoluta: cada corrida usa un generador con semilla derivada de
(seed, perfil, corrida) de forma estable. Misma config = mismos numeros.
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
import yaml

from aprendiz import simular_aprendiz
from diagnostico import diagnosticar, perfil_final
from predictor import construir_reglas, estimar

RESULTADOS_DIR = "resultados"

# Orden de columnas del CSV (una fila por turno por corrida). k_real es la
# columna mas importante: sin ella no hay verificacion. Nunca omitirla.
COLUMNAS = [
    "experimento",
    "corrida",
    "turno",
    "k_real",
    "o",
    "b",
    "V_constante",
    "V_decreciente",
    "V_con_piso",
    "b_suave",
    "brecha",
    "perfil_real",
    "perfil_estimado",
]

PERFIL_INDICE = {"calibrado": 0, "sobreconfiado": 1, "subconfiado": 2}


def cargar_config(ruta: str = "config.yaml") -> dict:
    """Load the experiment configuration from a YAML file.

    Input: `ruta`, path to the YAML config (default 'config.yaml').
    Output: a dict with keys 'defaults' and 'experimentos'."""
    with open(ruta, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def semilla_corrida(seed_base: int, perfil: str, corrida: int) -> np.random.Generator:
    """Generador reproducible y distinto por (perfil, corrida). default_rng acepta
    una lista de enteros como entropia estable (a diferencia de hash(str))."""
    return np.random.default_rng([seed_base, PERFIL_INDICE[perfil], corrida])


def correr_una_corrida(
    experimento: str,
    perfil: str,
    corrida: int,
    params: dict,
    defaults: dict,
) -> pd.DataFrame:
    """Ejecuta una corrida (T turnos) y devuelve su DataFrame de turnos."""
    T = defaults["T"]
    rho = defaults["rho"]
    ventana = defaults["ventana_M"]
    umbral = defaults["umbral"]

    rng = semilla_corrida(defaults["seed"], perfil, corrida)

    # 1) El aprendiz produce la verdad de terreno: (k_real, o, b) por turno.
    turnos = simular_aprendiz(
        k0=params["k0"], eta=params["eta"], perfil=perfil, T=T, rng=rng, rho=rho
    )
    k_real = [t.k_real for t in turnos]
    o = [t.o for t in turnos]
    b = [t.b for t in turnos]

    # 2) Los tres estimadores observan SOLO o, en paralelo (mismo aprendiz).
    reglas = construir_reglas(defaults["alpha_fijo"], defaults["alpha_min"])
    V = {nombre: estimar(o, regla) for nombre, regla in reglas.items()}

    # 3) Diagnostico de calibracion sobre la variante con_piso (la que mejor
    #    rastrea), separando estrictamente los canales: V solo vino de o.
    b_suave, brecha, _perfil_por_turno = diagnosticar(
        b, V["con_piso"], ventana=ventana, umbral=umbral
    )

    df = pd.DataFrame(
        {
            "experimento": experimento,
            "corrida": corrida,
            "turno": range(1, T + 1),
            "k_real": k_real,
            "o": o,
            "b": b,
            "V_constante": V["constante"],
            "V_decreciente": V["decreciente"],
            "V_con_piso": V["con_piso"],
            "b_suave": b_suave,
            "brecha": brecha,
            "perfil_real": perfil,
            # juicio final de la corrida, repetido en cada fila para conveniencia.
            # Se clasifica sobre la ventana de diagnostico (evita el efecto techo).
            "perfil_estimado": perfil_final(
                brecha,
                umbral=umbral,
                diag_ini=defaults.get("diag_ini", 10),
                diag_fin=defaults.get("diag_fin", 50),
            ),
        }
    )
    return df[COLUMNAS]


def correr_experimento(experimento: str, config: dict) -> list[str]:
    """Corre un experimento completo (todos sus perfiles) y escribe los CSV.

    Devuelve la lista de rutas de archivo escritas."""
    defaults = config["defaults"]
    if experimento not in config["experimentos"]:
        raise ValueError(f"experimento desconocido: {experimento}")
    params = config["experimentos"][experimento]

    perfiles = params["perfil"]
    if isinstance(perfiles, str):
        perfiles = [perfiles]

    os.makedirs(RESULTADOS_DIR, exist_ok=True)
    rutas: list[str] = []

    for perfil in perfiles:
        corridas = [
            correr_una_corrida(experimento, perfil, c, params, defaults)
            for c in range(defaults["R"])
        ]
        df = pd.concat(corridas, ignore_index=True)
        ruta = os.path.join(
            RESULTADOS_DIR,
            f"exp_{experimento}_{perfil}_{defaults['seed']}.csv",
        )
        df.to_csv(ruta, index=False)
        rutas.append(ruta)
        print(
            f"[{experimento}/{perfil}] {defaults['R']} corridas x {defaults['T']} "
            f"turnos -> {ruta}"
        )
    return rutas


def main() -> None:
    """CLI entry point: parse --config <A|B|C> or --all and run the requested
    experiment(s), writing one CSV per configuration into resultados/."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", help="experimento a correr (A, B o C)", default=None
    )
    parser.add_argument(
        "--all", action="store_true", help="corre todos los experimentos"
    )
    parser.add_argument(
        "--config-file", default="config.yaml", help="ruta del archivo de config"
    )
    args = parser.parse_args()

    config = cargar_config(args.config_file)

    if args.all:
        objetivos = list(config["experimentos"].keys())
    elif args.config:
        objetivos = [args.config]
    else:
        parser.error("indique --config <A|B|C> o --all")

    for exp in objetivos:
        correr_experimento(exp, config)


if __name__ == "__main__":
    main()
