"""
Script para extraer y muestrear las 250 consultas SQL base (semillas correctas).

Este paso construye el punto de partida (Gold Standard) de Titin-LLM a partir
del benchmark Spider. Para evitar que el modelo se sobreajuste a pocas tablas
o a consultas triviales, aplicamos un muestreo estratificado bidimensional:
- Por dificultad SQL: easy, medium, hard y extra.
- Por diversidad de esquemas: máximo 50 bases de datos distintas (tope inicial de 8 por BD).

Además, extraemos el DDL limpio (sin los INSERT INTO) y ejecutamos cada consulta
contra su SQLite real para guardar el resultado esperado como ground truth.
"""

import argparse
import json
import random
import re
import sqlite3
from collections import defaultdict
from pathlib import Path

# Fijamos la semilla para que el muestreo sea 100% reproducible en futuras corridas
random.seed(0)  # Tyrese Haliburton the king of NY

# Subimos 3 niveles desde src/titin_llm/data/build_correct.py hasta la raíz (Titin-LLM/)
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SPIDER_DIR = PROJECT_ROOT / "data" / "raw" / "spider_data"
DEFAULT_OUTPUT_FILE = PROJECT_ROOT / "data" / "interim" / "dataset_250_correctas.jsonl"

# Cuotas objetivo para las 250 instancias según su complejidad estructural
TARGET_COUNTS = {
    "easy": 62,     # ~24.8% - Consultas simples (SELECT / WHERE básico)
    "medium": 95,   # ~38.0% - Agrupamientos, ordenamientos o joins simples
    "hard": 48,     # ~19.2% - Múltiples joins, HAVING o subconsultas
    "extra": 45,    # ~18.0% - Operadores de conjunto (UNION/INTERSECT/EXCEPT) y anidamiento
}

# Restricciones para asegurar variedad de dominios relacionales
MAX_SCHEMAS = 50    # Tope de bases de datos distintas
MAX_PER_DB = 8      # Máximo inicial de consultas por base de datos


def obtener_esquema_ddl(db_id: str, database_dir: Path, tables_dict: dict) -> str:
    """
    Extrae únicamente la definición de tablas (CREATE TABLE, PK y FK) de una BD,
    dejando fuera los datos (INSERT INTO) para no inflar el contexto del prompt.

    Usa 3 niveles de respaldo por si algún archivo de Spider viene incompleto:
    1. Consulta directa a sqlite_master en el archivo .sqlite.
    2. Filtrado con regex sobre schema.sql.
    3. Reconstrucción manual a partir de los metadatos de tables.json.
    """
    # 1. Primera opción: leer el DDL directamente desde SQLite
    sqlite_path = database_dir / db_id / f"{db_id}.sqlite"
    if sqlite_path.exists():
        try:
            conn = sqlite3.connect(sqlite_path)
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT sql FROM sqlite_master
                WHERE type = 'table'
                  AND name NOT LIKE 'sqlite_%'
                  AND sql IS NOT NULL
                ORDER BY rowid;
                """
            )
            tablas_sql = [row[0].strip().rstrip(";") + ";" for row in cursor.fetchall()]
            conn.close()
            if tablas_sql:
                return "\n\n".join(tablas_sql)
        except Exception:
            pass

    # 2. Segundo intento: rescatar los CREATE TABLE desde schema.sql
    schema_path = database_dir / db_id / "schema.sql"
    if schema_path.exists():
        contenido = schema_path.read_text(encoding="utf-8", errors="ignore")
        creates = re.findall(
            r"CREATE\s+TABLE\b.*?;",
            contenido,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if creates:
            return "\n\n".join(stmt.strip() for stmt in creates)

    # 3. Último recurso: armar el DDL desde tables.json (columnas + PK + FK)
    db_info = tables_dict.get(db_id)
    if not db_info:
        return ""

    ddl_statements = []
    tables = db_info["table_names_original"]
    cols = db_info["column_names_original"]
    col_types = db_info["column_types"]
    primary_keys = set(db_info.get("primary_keys", []))
    foreign_keys = db_info.get("foreign_keys", [])

    for t_idx, t_name in enumerate(tables):
        col_defs = []
        table_pks = []

        for c_idx, (table_idx, col_name) in enumerate(cols):
            if table_idx == t_idx:
                c_type = col_types[c_idx].upper()
                col_defs.append(f"    {col_name} {c_type}")
                if c_idx in primary_keys:
                    table_pks.append(col_name)

        if table_pks:
            col_defs.append(f"    PRIMARY KEY ({', '.join(table_pks)})")

        for child_col_idx, parent_col_idx in foreign_keys:
            child_tbl_idx, child_col_name = cols[child_col_idx]
            if child_tbl_idx == t_idx:
                parent_tbl_idx, parent_col_name = cols[parent_col_idx]
                parent_tbl_name = tables[parent_tbl_idx]
                col_defs.append(
                    f"    FOREIGN KEY ({child_col_name}) REFERENCES {parent_tbl_name}({parent_col_name})"
                )

        ddl_statements.append(f"CREATE TABLE {t_name} (\n" + ",\n".join(col_defs) + "\n);")

    return "\n\n".join(ddl_statements)


def ejecutar_consulta_sqlite(db_id: str, database_dir: Path, sql_query: str) -> dict:
    """
    Corre la consulta correcta sobre su base de datos SQLite para verificar que
    funciona y guardar su salida (columnas, primeras 10 filas y total de filas).
    """
    sqlite_path = database_dir / db_id / f"{db_id}.sqlite"
    if not sqlite_path.exists():
        return {"error": f"Archivo de base de datos no encontrado en {sqlite_path}"}

    try:
        conn = sqlite3.connect(sqlite_path)
        cursor = conn.cursor()

        clean_query = sql_query.strip().rstrip(";")
        cursor.execute(clean_query)

        rows = cursor.fetchall()
        columns = [desc[0] for desc in cursor.description] if cursor.description else []
        conn.close()

        return {
            "columnas": columns,
            "filas": rows[:10],
            "total_filas_obtenidas": len(rows),
        }
    except Exception as e:
        return {"error": f"Fallo de ejecución: {str(e)}"}


def evaluar_dificultad(sql_parsed: dict) -> str:
    """
    Calcula la dificultad ('easy', 'medium', 'hard', 'extra') revisando el AST
    de Spider cuando la consulta no trae la etiqueta explícita en el JSON.
    """
    score = 0
    if sql_parsed.get("where"):
        score += 1
    if sql_parsed.get("groupBy"):
        score += 1
    if sql_parsed.get("having"):
        score += 2
    if sql_parsed.get("orderBy"):
        score += 1
    if sql_parsed.get("limit"):
        score += 1

    # Sumamos puntos según la cantidad de tablas unidas en el FROM
    tables = sql_parsed.get("from", {}).get("table_units", [])
    if len(tables) > 1:
        score += len(tables) - 1

    # Los operadores de conjuntos suben bastante la complejidad
    if sql_parsed.get("intersect"):
        score += 3
    if sql_parsed.get("union"):
        score += 3
    if sql_parsed.get("except"):
        score += 3

    if score <= 1:
        return "easy"
    elif score <= 3:
        return "medium"
    elif score <= 5:
        return "hard"
    else:
        return "extra"


def build_correct_dataset(
    spider_dir: Path = DEFAULT_SPIDER_DIR,
    output_file: Path = DEFAULT_OUTPUT_FILE,
) -> None:
    train_file = spider_dir / "train_spider.json"
    tables_file = spider_dir / "tables.json"
    database_dir = spider_dir / "database"

    if not train_file.exists() or not tables_file.exists():
        raise FileNotFoundError(f"No se encontraron los archivos de Spider en: {spider_dir}")

    print("Cargando archivos fuente del benchmark Spider...")
    with train_file.open("r", encoding="utf-8") as f:
        train_data = json.load(f)

    with tables_file.open("r", encoding="utf-8") as f:
        tables_data = json.load(f)

    tables_dict = {db["db_id"]: db for db in tables_data}

    # Agrupamos todas las consultas por [base_de_datos][dificultad]
    db_difficulties = defaultdict(lambda: defaultdict(list))
    for item in train_data:
        diff = item.get("difficulty") or evaluar_dificultad(item.get("sql", {}))
        item["dificultad_asignada"] = diff
        db_difficulties[item["db_id"]][diff].append(item)

    # Elegimos las 50 bases de datos priorizando las que tienen consultas 'extra' y 'hard',
    # ya que son las más escasas en Spider y cuestan más de cubrir
    candidate_dbs = list(db_difficulties.keys())
    random.shuffle(candidate_dbs)
    candidate_dbs.sort(
        key=lambda d: (
            len(db_difficulties[d]["extra"]) > 0,
            len(db_difficulties[d]["hard"]) > 0,
            len(db_difficulties[d]["medium"]) > 0,
            len(db_difficulties[d]["easy"]) > 0,
            sum(len(q) for q in db_difficulties[d].values()),
        ),
        reverse=True,
    )

    selected_schemas = set(candidate_dbs[:MAX_SCHEMAS])
    print(f"Universo cerrado de esquemas relacionales seleccionados: {len(selected_schemas)}")

    # Filtramos el pool para trabajar solo dentro de esos 50 esquemas
    pool_by_difficulty = defaultdict(lambda: defaultdict(list))
    for db_id in selected_schemas:
        for diff, items in db_difficulties[db_id].items():
            pool_by_difficulty[diff][db_id].extend(items)

    selected_raw = []
    db_usage_counter = defaultdict(int)

    print("Ejecutando muestreo estratificado bidimensional...")
    for diff, target in TARGET_COUNTS.items():
        current_selected = []
        available_dbs = list(pool_by_difficulty[diff].keys())
        random.shuffle(available_dbs)
        available_dbs.sort(key=lambda d: db_usage_counter[d])

        # Fase 1: Reparto equitativo (Round-Robin) sin pasarnos de MAX_PER_DB
        while len(current_selected) < target and available_dbs:
            for db_id in list(available_dbs):
                if len(current_selected) >= target:
                    break
                if db_usage_counter[db_id] >= MAX_PER_DB:
                    available_dbs.remove(db_id)
                    continue

                queries = pool_by_difficulty[diff][db_id]
                if queries:
                    idx = random.randrange(len(queries))
                    item = queries.pop(idx)
                    current_selected.append(item)
                    db_usage_counter[db_id] += 1
                else:
                    available_dbs.remove(db_id)

        # Fase 2: Si en algún nivel difícil faltaron consultas por el tope de 8,
        # relajamos MAX_PER_DB pero siempre dentro de los mismos 50 esquemas
        if len(current_selected) < target:
            dbs_restantes = [db for db in pool_by_difficulty[diff].keys() if pool_by_difficulty[diff][db]]
            dbs_restantes.sort(key=lambda d: db_usage_counter[d])
            while len(current_selected) < target and dbs_restantes:
                for db_id in list(dbs_restantes):
                    if len(current_selected) >= target:
                        break
                    queries = pool_by_difficulty[diff][db_id]
                    if queries:
                        idx = random.randrange(len(queries))
                        item = queries.pop(idx)
                        current_selected.append(item)
                        db_usage_counter[db_id] += 1
                    else:
                        dbs_restantes.remove(db_id)

        selected_raw.extend(current_selected)
        print(f" -> Nivel '{diff}': {len(current_selected)}/{target} instancias seleccionadas.")

    # Nos aseguramos de que la carpeta data/interim/ exista antes de escribir
    output_file.parent.mkdir(parents=True, exist_ok=True)

    print("\nExtrayendo esquemas DDL limpios, verificando ejecución en SQLite y serializando en JSONL...")
    total_escritos = 0

    with output_file.open("w", encoding="utf-8") as f_out:
        for idx, item in enumerate(selected_raw):
            db_id = item["db_id"]
            enunciado = item["question"]
            consulta_sql = item["query"]

            esquema_ddl = obtener_esquema_ddl(db_id, database_dir, tables_dict)
            resultado_ejecucion = ejecutar_consulta_sqlite(db_id, database_dir, consulta_sql)

            instancia = {
                "id": idx + 1,
                "base_de_datos": db_id,
                "dificultad": item["dificultad_asignada"],
                "enunciado del problema": enunciado,
                "esquema de base de datos": esquema_ddl,
                "consulta sql a evaluar": consulta_sql,
                "resultado esperado": resultado_ejecucion,
                "consulta sql correcta": consulta_sql,
            }

            f_out.write(json.dumps(instancia, ensure_ascii=False) + "\n")
            total_escritos += 1

    print("\nProceso finalizado exitosamente.")
    print(f"Archivo generado: {output_file}")
    print(f"Total de instancias escritas: {total_escritos}")
    print(f"Esquemas relacionales únicos representados: {len(db_usage_counter)} (Límite: {MAX_SCHEMAS})")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Genera las 250 semillas SQL correctas desde Spider.")
    parser.add_argument(
        "--spider-dir",
        type=Path,
        default=DEFAULT_SPIDER_DIR,
        help="Directorio raíz de Spider (debe contener train_spider.json, tables.json y database/).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_FILE,
        help="Ruta de salida para el archivo JSONL de semillas.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    build_correct_dataset(spider_dir=args.spider_dir, output_file=args.output)