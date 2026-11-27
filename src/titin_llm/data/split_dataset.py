"""
Script de partición estratificada y libre de fuga de esquemas (Cross-Database Split).

Divide los 1.000 registros de 'dataset_1000_titin.jsonl' en tres particiones
completamente disjuntas a nivel de base de datos:
- data/processed/train.jsonl (~70% / ~700 registros)
- data/processed/val.jsonl   (~15% / ~150 registros)
- data/processed/test.jsonl  (~15% / ~150 registros)

Decisiones metodológicas clave para la evaluación:
1. Cero fuga de esquemas (Data Leakage): ninguna tabla o base de datos vista en
   entrenamiento aparece en validación o test, obligando al modelo a generalizar
   a esquemas DDL nuevos.
2. Mantenemos balanceadas las proporciones de dificultad de Spider (easy, medium,
   hard, extra) y las categorías de error de Taipalus en los tres splits.
3. Las semillas con respaldo determinista {58, 81, 131, 182} se fijan en 'train'
   para que 'val' y 'test' queden 100% puros de generación sintética por LLM.
"""

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

# Subimos 3 niveles desde src/titin_llm/data/split_dataset.py hasta la raíz (Titin-LLM/)
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATASET_FILE = PROJECT_ROOT / "data" / "processed" / "dataset_1000_titin.jsonl"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
SEMILLAS_RESPALDO_DETERMINISTA = {58, 81, 131, 182}
ITERACIONES_BUSQUEDA = 15000
SEED_SHUFFLE_EXPORT = 0


def obtener_nivel_error(reg: dict) -> int:
    """Devuelve 0 si la consulta es válida, o 1, 2, 3 según cuántos errores simultáneos tiene."""
    if reg["es_valida"]:
        return 0
    return reg["categoria_error"].count("+") + 1


def calcular_distribuciones_globales(datos: list[dict]) -> dict:
    """Saca las proporciones reales del dataset completo para usarlas como referencia al balancear."""
    total = len(datos)
    return {
        "dificultad": {
            k: v / total for k, v in Counter(r["dificultad"] for r in datos).items()
        },
        "nivel_error": {
            k: v / total for k, v in Counter(obtener_nivel_error(r) for r in datos).items()
        },
        "categoria_error": {
            k: v / total for k, v in Counter(r["categoria_error"] for r in datos).items()
        },
    }


def evaluar_particion(
    splits: dict[str, list[dict]],
    total_regs: int,
    total_dbs: int,
    dist_global: dict,
) -> float:
    """
    Calcula qué tanto se desvía una partición candidata respecto a las proporciones
    ideales (mientras más bajo el puntaje, más equilibrados quedan train, val y test).
    """
    penalizacion_total = 0.0

    for nombre, ratio in RATIOS.items():
        regs = splits[nombre]
        n = len(regs)
        if n == 0:
            return float("inf")

        # 1. Desviación en cantidad total de registros (peso: 4.0)
        obj_regs = total_regs * ratio
        err_regs = abs(n - obj_regs) / total_regs

        # 2. Desviación en cantidad de bases de datos distintas (peso: 2.0)
        dbs_split = len({r["base_de_datos"] for r in regs})
        obj_dbs = total_dbs * ratio
        err_dbs = abs(dbs_split - obj_dbs) / total_dbs

        # 3. Desviación en niveles de dificultad Spider (peso: 2.5)
        cnt_dif = Counter(r["dificultad"] for r in regs)
        err_dif = sum(
            abs((cnt_dif.get(k, 0) / n) - prop_g)
            for k, prop_g in dist_global["dificultad"].items()
        )

        # 4. Desviación en cantidad de errores 0, 1, 2, 3 (peso: 3.0)
        cnt_niv = Counter(obtener_nivel_error(r) for r in regs)
        err_niv = sum(
            abs((cnt_niv.get(k, 0) / n) - prop_g)
            for k, prop_g in dist_global["nivel_error"].items()
        )

        # 5. Desviación en las 8 combinaciones exactas de error (peso: 1.5)
        cnt_cat = Counter(r["categoria_error"] for r in regs)
        err_cat = sum(
            abs((cnt_cat.get(k, 0) / n) - prop_g)
            for k, prop_g in dist_global["categoria_error"].items()
        )

        penalizacion_total += (
            4.0 * err_regs
            + 2.0 * err_dbs
            + 2.5 * err_dif
            + 3.0 * err_niv
            + 1.5 * err_cat
        )

    return penalizacion_total


def split_dataset(
    dataset_file: Path = DEFAULT_DATASET_FILE,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> None:
    if not dataset_file.exists():
        raise FileNotFoundError(f"No se encontró el dataset completo: {dataset_file}")

    with dataset_file.open("r", encoding="utf-8") as f:
        datos = [json.loads(line) for line in f if line.strip()]

    total_regs = len(datos)
    por_db = defaultdict(list)
    dbs_fijas_train = set()

    # Agrupamos los registros por base de datos para mover bloques completos y evitar fugas
    for reg in datos:
        por_db[reg["base_de_datos"]].append(reg)
        if reg["seed_id"] in SEMILLAS_RESPALDO_DETERMINISTA:
            dbs_fijas_train.add(reg["base_de_datos"])

    todas_dbs = sorted(por_db.keys())
    total_dbs = len(todas_dbs)
    dbs_libres = [db for db in todas_dbs if db not in dbs_fijas_train]

    dist_global = calcular_distribuciones_globales(datos)

    mejor_splits = None
    mejor_score = float("inf")

    # Probamos 15.000 ordenamientos aleatorios distintos y nos quedamos con el reparto
    # de bases de datos que minimice las diferencias de distribución entre los 3 splits
    for semilla in range(ITERACIONES_BUSQUEDA):
        rng = random.Random(semilla)
        candidatas = list(dbs_libres)
        rng.shuffle(candidatas)

        splits = {"train": [], "val": [], "test": []}
        objetivos = {k: total_regs * v for k, v in RATIOS.items()}

        # Fijamos primero en 'train' las BD que contienen los casos con respaldo determinista
        for db in sorted(dbs_fijas_train):
            splits["train"].extend(por_db[db])

        # Vamos asignando cada BD restante al split que tenga mayor déficit relativo de filas
        for db in candidatas:
            grupo = por_db[db]
            destino = max(
                splits.keys(),
                key=lambda k: (objetivos[k] - len(splits[k])) / objetivos[k],
            )
            splits[destino].extend(grupo)

        score = evaluar_particion(splits, total_regs, total_dbs, dist_global)
        if score < mejor_score:
            mejor_score = score
            mejor_splits = splits

    # Comprobación de seguridad: ningún esquema puede repetirse entre particiones
    dbs_train = {r["base_de_datos"] for r in mejor_splits["train"]}
    dbs_val = {r["base_de_datos"] for r in mejor_splits["val"]}
    dbs_test = {r["base_de_datos"] for r in mejor_splits["test"]}
    assert (
        dbs_train.isdisjoint(dbs_val)
        and dbs_train.isdisjoint(dbs_test)
        and dbs_val.isdisjoint(dbs_test)
    ), "Error crítico: se detectó solapamiento de bases de datos entre particiones."
    assert (dbs_train | dbs_val | dbs_test) == set(todas_dbs), (
        "Error crítico: no se cubrieron todas las bases de datos disponibles."
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("PARTICIÓN ESTRATIFICADA Y RANDOMIZADA SIN FUGA DE ESQUEMAS (70% / 15% / 15%)")
    print("=" * 78)
    print(f"Total global: {total_regs} registros | {total_dbs} bases de datos únicas\n")

    rng_export = random.Random(SEED_SHUFFLE_EXPORT)

    # Mezclamos las filas dentro de cada split (para no dejar juntas las 4 variantes
    # de la misma semilla durante el entrenamiento) y exportamos en data/processed/
    for nombre in ["train", "val", "test"]:
        regs = list(mejor_splits[nombre])
        rng_export.shuffle(regs)
        n = len(regs)
        dbs_split = len({r["base_de_datos"] for r in regs})
        out_path = output_dir / f"{nombre}.jsonl"

        with out_path.open("w", encoding="utf-8") as f_out:
            for r in regs:
                f_out.write(json.dumps(r, ensure_ascii=False) + "\n")

        cnt_dif = Counter(r["dificultad"] for r in regs)
        cnt_niv = Counter(obtener_nivel_error(r) for r in regs)

        dif_str = " | ".join(
            f"{k}: {cnt_dif.get(k, 0)} ({cnt_dif.get(k, 0)/n*100:.1f}%)"
            for k in ["easy", "medium", "hard", "extra"]
        )
        niv_str = " | ".join(
            f"{k}-err: {cnt_niv.get(k, 0)} ({cnt_niv.get(k, 0)/n*100:.1f}%)"
            for k in [0, 1, 2, 3]
        )

        print(f"[{nombre.upper():<5}] -> {out_path.relative_to(PROJECT_ROOT)}")
        print(f"  • Registros     : {n:3d} ({n/total_regs*100:5.1f}%)")
        print(f"  • Bases de datos: {dbs_split:3d} ({dbs_split/total_dbs*100:5.1f}%)")
        print(f"  • Dificultad    : {dif_str}")
        print(f"  • Errores       : {niv_str}\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Divide el dataset Titin-LLM en train, val y test sin fuga de esquemas.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_FILE, help="Ruta al dataset_1000_titin.jsonl.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Directorio donde guardar train/val/test.jsonl.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    split_dataset(dataset_file=args.dataset, output_dir=args.output_dir)