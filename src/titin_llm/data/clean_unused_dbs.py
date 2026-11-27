"""
Script de limpieza de bases de datos de Spider no utilizadas en el experimento.

El benchmark Spider trae más de 160 bases de datos SQLite que ocupan bastante
espacio en disco y alargan los tiempos de transferencia entre mi PC local y
el servidor Linux. Como nuestro muestreo estratificado trabaja sobre un universo
cerrado de 50 esquemas (registrados en dataset_250_correctas.jsonl), este script:
1. Elimina las carpetas .sqlite de las bases de datos que no fueron seleccionadas.
2. Filtra 'tables.json' dejando solo los 50 esquemas activos (guardando un .bak).
"""

import argparse
import json
import shutil
from pathlib import Path

# Subimos 3 niveles desde src/titin_llm/data/clean_unused_dbs.py hasta la raíz (Titin-LLM/)
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_INPUT_JSONL = PROJECT_ROOT / "data" / "interim" / "dataset_250_correctas.jsonl"
DEFAULT_SPIDER_DIR = PROJECT_ROOT / "data" / "raw" / "spider_data"


def obtener_tamano_carpeta(ruta: Path) -> int:
    """Calcula el peso total en bytes de una carpeta y todos sus subarchivos."""
    total = 0
    for archivo in ruta.rglob("*"):
        if archivo.is_file() and not archivo.is_symlink():
            total += archivo.stat().st_size
    return total


def formatear_bytes(bytes_size: float) -> str:
    """Convierte bytes a una unidad legible (KB, MB, GB) para el reporte en consola."""
    for unidad in ["B", "KB", "MB", "GB"]:
        if bytes_size < 1024.0:
            return f"{bytes_size:.2f} {unidad}"
        bytes_size /= 1024.0
    return f"{bytes_size:.2f} TB"


def clean_unused_databases(
    input_jsonl: Path = DEFAULT_INPUT_JSONL,
    spider_dir: Path = DEFAULT_SPIDER_DIR,
    dry_run: bool = True,
) -> None:
    database_dir = spider_dir / "database"

    if not input_jsonl.exists():
        raise FileNotFoundError(f"No se encontró el archivo de semillas: {input_jsonl}")
    if not database_dir.exists():
        raise FileNotFoundError(f"No se encontró el directorio de bases de datos: {database_dir}")

    # 1. Leemos las 250 semillas para identificar las 50 bases de datos que sí usamos
    dbs_activas = set()
    with input_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                registro = json.loads(line)
                dbs_activas.add(registro["base_de_datos"])

    print(f"Bases de datos únicas requeridas por los 250 casos: {len(dbs_activas)}")
    print(f"Modo simulación (DRY_RUN): {'ACTIVADO (no se borrará nada)' if dry_run else 'DESACTIVADO (ELIMINACIÓN REAL)'}\n")

    # 2. Revisamos todas las subcarpetas dentro de data/raw/spider_data/database/
    carpetas_existentes = [d for d in database_dir.iterdir() if d.is_dir()]

    conservadas = []
    eliminadas = []
    espacio_liberado = 0

    for carpeta_db in sorted(carpetas_existentes, key=lambda p: p.name):
        if carpeta_db.name in dbs_activas:
            conservadas.append(carpeta_db.name)
        else:
            tamano = obtener_tamano_carpeta(carpeta_db)
            espacio_liberado += tamano
            eliminadas.append((carpeta_db.name, tamano))
            if not dry_run:
                shutil.rmtree(carpeta_db)

    # Alerta de seguridad por si alguna de las 50 BDs requeridas no estuviera en disco
    faltantes = dbs_activas - set(conservadas)
    if faltantes:
        print(f"ADVERTENCIA: Faltan {len(faltantes)} bases de datos en {database_dir}: {faltantes}\n")

    print(f"Carpetas de BD a CONSERVAR: {len(conservadas)}")
    print(f"Carpetas de BD a ELIMINAR : {len(eliminadas)} (Espacio a liberar: {formatear_bytes(espacio_liberado)})")

    # 3. También depuramos tables.json para dejar solo los metadatos de nuestros 50 esquemas
    tables_path = spider_dir / "tables.json"
    if tables_path.exists():
        with tables_path.open("r", encoding="utf-8") as f:
            tables_data = json.load(f)

        tables_filtradas = [t for t in tables_data if t.get("db_id") in dbs_activas]
        print(f"\nEsquemas en tables.json: {len(tables_data)} originales -> {len(tables_filtradas)} conservados.")

        if not dry_run:
            # Guardamos copia de respaldo antes de sobrescribir el JSON original
            backup_path = tables_path.with_suffix(".json.bak")
            shutil.copy2(tables_path, backup_path)
            with tables_path.open("w", encoding="utf-8") as f:
                json.dump(tables_filtradas, f, indent=2, ensure_ascii=False)
            print(f"tables.json actualizado (respaldo guardado en {backup_path.name}).")

    if dry_run:
        print("\n--> Vista previa completada. Ejecuta con '--execute' para borrar realmente los archivos.")
    else:
        print("\nLimpieza completada exitosamente.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Elimina las BDs de Spider no incluidas en dataset_250_correctas.jsonl.")
    parser.add_argument("--seeds", type=Path, default=DEFAULT_INPUT_JSONL, help="Ruta a dataset_250_correctas.jsonl.")
    parser.add_argument("--spider-dir", type=Path, default=DEFAULT_SPIDER_DIR, help="Ruta a data/raw/spider_data.")
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Ejecuta el borrado real en disco (por defecto corre en modo simulación).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    clean_unused_databases(
        input_jsonl=args.seeds,
        spider_dir=args.spider_dir,
        dry_run=not args.execute,
    )