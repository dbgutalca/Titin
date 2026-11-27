"""
Script de generación sintética del dataset (dataset_1000_titin.jsonl) mediante Self-Instruct.

A partir de las 250 consultas semilla correctas (dataset_250_correctas.jsonl), este script
construye un corpus de 1.000 instancias (4 por semilla: 1 válida + 3 con errores controlados)
usando un LLM local vía Ollama (por defecto gpt-oss:20b).

Para evitar que el modelo generador "alucine" etiquetas falsas (por ejemplo, decir que un
error es conceptual cuando en realidad no compila), aplicamos una validación híbrida en dos capas:
1. Validación estática del AST bajo SQL estándar (sqlglot + DDL) para atrapar fallos
   gramaticales o semánticos que SQLite suele perdonar (como ONLY_FULL_GROUP_BY o tipos).
2. Ejecución real sobre los archivos .sqlite de Spider para comprobar el comportamiento empírico.
"""

import argparse
import json
import os
import random
import re
import sqlite3
import sys
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

import sqlglot
from openai import OpenAI
from sqlglot import exp
from sqlglot.errors import ParseError

# Fijamos semilla para mantener la misma asignación de errores por semilla entre corridas
random.seed(0)

# Subimos 3 niveles desde src/titin_llm/data/self_instruct.py hasta la raíz (Titin-LLM/)
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_INPUT_FILE = PROJECT_ROOT / "data" / "interim" / "dataset_250_correctas.jsonl"
DEFAULT_OUTPUT_FILE = PROJECT_ROOT / "data" / "processed" / "dataset_1000_titin.jsonl"
DEFAULT_DATABASE_DIR = PROJECT_ROOT / "data" / "raw" / "spider_data" / "database"

# Configuración por defecto del servidor local Ollama (respetando variable de entorno si existe)
DEFAULT_MODELO_LOCAL = "gpt-oss:20b"
_env_host = os.getenv("OLLAMA_HOST", "127.0.0.1:11506")
DEFAULT_OLLAMA_URL = _env_host if _env_host.startswith("http") else f"http://{_env_host}"

# Guardamos en memoria el catálogo de cada BD para no re-parsear el DDL 1.000 veces
CACHE_CATALOGOS_DDL: dict[str, dict] = {}

# Definiciones de la taxonomía de Taipalus et al.
DESCRIPCIONES_TAXONOMIA = {
    "SINTACTICO": (
        "Infracción gramatical estricta del lenguaje SQL estándar (ANSI-SQL) que impide el parseo de la consulta. "
        "Ejemplos: palabras clave mal escritas (e.g., 'SELEC', 'WHER'), comas faltantes o sobrantes, "
        "paréntesis no balanceados, cláusulas en orden ilegal (e.g., FROM antes de SELECT, WHERE después de GROUP BY), "
        "o cláusula HAVING sin GROUP BY."
    ),
    "SEMANTICO": (
        "La consulta es sintácticamente válida en SQL estándar, pero viola las reglas del catálogo relacional, "
        "el tipado estricto o las reglas de agregación estándar (ONLY_FULL_GROUP_BY). "
        "Ejemplos: referenciar tablas o columnas inexistentes en el DDL, proyectar columnas en SELECT que no están "
        "en GROUP BY ni dentro de una función de agregación, usar funciones de agregación (COUNT, SUM, AVG) en WHERE, "
        "incompatibilidad estricta de tipos (e.g., operador LIKE sobre columnas numéricas o comparar INT con texto), "
        "o unir en JOIN columnas de tipos incompatibles."
    ),
    "CONCEPTUAL": (
        "La consulta es sintáctica y semánticamente válida en SQL estándar (ejecuta sin errores de compilación ni de motor), "
        "pero NO resuelve la intención del problema ni la necesidad de información expresada en el enunciado. "
        "Ejemplos: usar INNER JOIN en lugar de LEFT JOIN (excluyendo registros requeridos), usar OR en vez de AND "
        "(o viceversa en la lógica booleana), filtrar en WHERE en lugar de HAVING (o al revés), "
        "agrupar por la columna incorrecta, omitir DISTINCT cuando se piden valores únicos, o invertir ORDER BY (ASC/DESC)."
    ),
}


# =========================================================================
# 1. BARRA DE PROGRESO EN CONSOLA
# =========================================================================
def mostrar_barra_progreso(
    actual: int,
    total: int,
    tiempo_inicio: float,
    semilla_actual: int,
    total_semillas: int,
) -> None:
    """Muestra el avance en tiempo real y estima cuánto falta para terminar."""
    porcentaje = (actual / total) * 100 if total > 0 else 100.0
    ancho_barra = 30
    bloques_llenos = int(ancho_barra * actual // total) if total > 0 else ancho_barra
    barra = "█" * bloques_llenos + "░" * (ancho_barra - bloques_llenos)

    transcurrido = time.time() - tiempo_inicio
    if actual > 0:
        velocidad = actual / transcurrido
        restante = (total - actual) / velocidad
        eta_str = f"{int(restante // 60):02d}:{int(restante % 60):02d}"
    else:
        eta_str = "--:--"

    trans_str = f"{int(transcurrido // 60):02d}:{int(transcurrido % 60):02d}"

    linea = (
        f"\rProgreso JSONL: [{barra}] {porcentaje:5.1f}% "
        f"({actual}/{total} líneas | Semilla {semilla_actual}/{total_semillas}) "
        f"| Tiempo: {trans_str} | ETA: {eta_str}   "
    )
    sys.stdout.write(linea)
    sys.stdout.flush()


# =========================================================================
# 2. CONTROL DEL SERVIDOR OLLAMA Y LIMPIEZA DE VRAM
# =========================================================================
def conectar_y_cargar_modelo(ollama_url: str, modelo_local: str) -> None:
    """Comprueba que Ollama esté corriendo y precarga los pesos en GPU."""
    try:
        with urllib.request.urlopen(f"{ollama_url}/api/tags", timeout=5) as resp:
            if resp.status != 200:
                raise RuntimeError(f"Ollama respondió con estado HTTP {resp.status}.")
            modelos_locales = [
                m["name"] for m in json.loads(resp.read().decode("utf-8")).get("models", [])
            ]
    except Exception as e:
        raise RuntimeError(
            f"No se pudo conectar a Ollama en {ollama_url}. "
            "Verifica que el servidor esté levantado antes de correr el script."
        ) from e

    if modelo_local not in modelos_locales:
        raise ValueError(
            f"El modelo '{modelo_local}' no está descargado en Ollama. "
            f"Modelos disponibles: {modelos_locales}. Ejecuta 'ollama pull {modelo_local}'."
        )

    print(f"Conectado a Ollama ({ollama_url}). Cargando '{modelo_local}' en VRAM...")
    payload = json.dumps({"model": modelo_local, "keep_alive": "30m"}).encode("utf-8")
    req = urllib.request.Request(
        f"{ollama_url}/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        resp.read()
    print(f"Modelo '{modelo_local}' cargado y listo para inferencia.\n")


def liberar_vram_modelo(ollama_url: str, modelo_local: str) -> None:
    """Descarga el modelo de la GPU al terminar para no dejar VRAM bloqueada en el servidor."""
    print(f"\n\nLiberando memoria VRAM: descargando '{modelo_local}'...")
    try:
        payload = json.dumps({"model": modelo_local, "keep_alive": 0}).encode("utf-8")
        req = urllib.request.Request(
            f"{ollama_url}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            resp.read()
        print("Memoria VRAM liberada correctamente.")
    except Exception as e:
        print(f"Aviso durante la liberación de VRAM: {e}")


# =========================================================================
# 3. VALIDADOR HÍBRIDO: AST ANSI-SQL (SQLGLOT) + EJECUCIÓN EN SQLITE
# =========================================================================
def obtener_catalogo_ddl(db_id: str, esquema_ddl: str) -> dict:
    """
    Parsea los CREATE TABLE del DDL para armar un mapa rápido de tablas,
    columnas y tipos normalizados (NUMERIC, TEXT, DATE, OTHER).
    """
    if db_id in CACHE_CATALOGOS_DDL:
        return CACHE_CATALOGOS_DDL[db_id]

    catalogo = {}
    bloques = re.findall(
        r"CREATE\s+TABLE\s+[`\"\[\]]?(\w+)[`\"\[\]]?\s*\((.*?)\);",
        esquema_ddl,
        flags=re.IGNORECASE | re.DOTALL,
    )
    for tabla, cuerpo in bloques:
        t_low = tabla.lower()
        catalogo[t_low] = {}
        for linea in cuerpo.splitlines():
            linea = linea.strip().rstrip(",")
            if not linea or linea.upper().startswith(("PRIMARY KEY", "FOREIGN KEY", "CONSTRAINT", "UNIQUE", "CHECK")):
                continue
            partes = linea.split()
            if len(partes) >= 2:
                col = partes[0].strip('`"[]').lower()
                tipo_raw = partes[1].upper()
                if any(k in tipo_raw for k in ("INT", "NUM", "DEC", "FLOAT", "REAL", "DOUBLE")):
                    tipo_norm = "NUMERIC"
                elif any(k in tipo_raw for k in ("CHAR", "TEXT", "CLOB", "VARCHAR", "STR")):
                    tipo_norm = "TEXT"
                elif any(k in tipo_raw for k in ("DATE", "TIME")):
                    tipo_norm = "DATE"
                else:
                    tipo_norm = "OTHER"
                catalogo[t_low][col] = tipo_norm

    CACHE_CATALOGOS_DDL[db_id] = catalogo
    return catalogo


def validar_sql_estandar(query_sql: str, db_id: str, esquema_ddl: str) -> dict:
    """
    Revisa la consulta con sqlglot (dialecto Postgres/ANSI) porque SQLite es demasiado
    permisivo (acepta columnas fuera de GROUP BY o compara números con strings sin quejarse).
    """
    # Capa 1: Gramática estricta ANSI-SQL
    try:
        ast = sqlglot.parse_one(query_sql, read="postgres")
    except ParseError as e:
        return {"valido_estandar": False, "tipo_fallo": "SINTACTICO", "detalle": f"Error de sintaxis ANSI-SQL: {e}"}

    if ast is None:
        return {"valido_estandar": False, "tipo_fallo": "SINTACTICO", "detalle": "Sentencia SQL vacía o no parseable."}

    for select_node in ast.find_all(exp.Select):
        if select_node.args.get("having") and not select_node.args.get("group"):
            return {
                "valido_estandar": False,
                "tipo_fallo": "SINTACTICO",
                "detalle": "Cláusula HAVING utilizada sin una cláusula GROUP BY.",
            }

    # Capa 2: Reglas semánticas contra el esquema DDL
    catalogo = obtener_catalogo_ddl(db_id, esquema_ddl)
    if not catalogo:
        return {"valido_estandar": True, "tipo_fallo": None, "detalle": None}

    ctes = {cte.alias_or_name.lower() for cte in ast.find_all(exp.CTE)}
    tablas_en_query = {}
    for tbl in ast.find_all(exp.Table):
        nombre_real = tbl.name.lower()
        if nombre_real in ctes:
            continue
        if nombre_real not in catalogo:
            return {
                "valido_estandar": False,
                "tipo_fallo": "SEMANTICO",
                "detalle": f"La tabla '{tbl.name}' no existe en el esquema DDL.",
            }
        alias = tbl.alias.lower() if tbl.alias else nombre_real
        tablas_en_query[alias] = nombre_real

    columnas_validas = {}
    for alias, nombre_real in tablas_en_query.items():
        for col, tipo in catalogo[nombre_real].items():
            columnas_validas[(alias, col)] = tipo
            columnas_validas[(None, col)] = tipo

    alias_select = {
        alias_node.alias.lower()
        for alias_node in ast.find_all(exp.Alias)
        if alias_node.alias
    }

    # Verificamos que todas las columnas existan en las tablas del FROM/JOIN
    for col_node in ast.find_all(exp.Column):
        c_name = col_node.name.lower()
        t_prefix = col_node.table.lower() if col_node.table else None
        if t_prefix:
            if t_prefix in ctes:
                continue
            if t_prefix not in tablas_en_query:
                return {
                    "valido_estandar": False,
                    "tipo_fallo": "SEMANTICO",
                    "detalle": f"Alias o tabla '{col_node.table}' no declarado en FROM/JOIN.",
                }
            if c_name not in catalogo[tablas_en_query[t_prefix]]:
                return {
                    "valido_estandar": False,
                    "tipo_fallo": "SEMANTICO",
                    "detalle": f"La columna '{col_node.name}' no pertenece a la tabla '{col_node.table}'.",
                }
        else:
            if (None, c_name) not in columnas_validas and c_name not in alias_select and not ctes:
                return {
                    "valido_estandar": False,
                    "tipo_fallo": "SEMANTICO",
                    "detalle": f"La columna '{col_node.name}' no existe en las tablas seleccionadas.",
                }

    # No se permiten funciones de agregación (COUNT, SUM, etc.) dentro del WHERE
    for where_node in ast.find_all(exp.Where):
        if where_node.find(exp.AggFunc):
            return {
                "valido_estandar": False,
                "tipo_fallo": "SEMANTICO",
                "detalle": "Uso ilegal de función de agregación dentro de la cláusula WHERE.",
            }

    # Regla estándar ONLY_FULL_GROUP_BY
    for select_node in ast.find_all(exp.Select):
        group_node = select_node.args.get("group")
        proyecciones = select_node.expressions
        tiene_agregacion = any(p.find(exp.AggFunc) for p in proyecciones)

        if group_node or tiene_agregacion:
            cols_agrupadas = set()
            if group_node:
                for g_expr in group_node.expressions:
                    for c in g_expr.find_all(exp.Column):
                        cols_agrupadas.add(c.name.lower())

            for proj in proyecciones:
                if isinstance(proj, exp.Star) or proj.find(exp.AggFunc):
                    continue
                for c in proj.find_all(exp.Column):
                    if c.name.lower() not in cols_agrupadas:
                        return {
                            "valido_estandar": False,
                            "tipo_fallo": "SEMANTICO",
                            "detalle": f"Violación ONLY_FULL_GROUP_BY: '{c.name}' debe estar en GROUP BY o agregada.",
                        }

    # LIKE aplicado sobre una columna numérica es un error semántico de tipos en SQL estándar
    for like_node in ast.find_all((exp.Like, exp.ILike)):
        col_izq = like_node.this.find(exp.Column) if like_node.this else None
        if col_izq:
            t_pref = col_izq.table.lower() if col_izq.table else None
            tipo_col = columnas_validas.get((t_pref, col_izq.name.lower()))
            if tipo_col == "NUMERIC":
                return {
                    "valido_estandar": False,
                    "tipo_fallo": "SEMANTICO",
                    "detalle": f"Incompatibilidad de tipos: operador LIKE aplicado sobre columna numérica '{col_izq.name}'.",
                }

    # Comparaciones directas entre columna numérica y literal de texto (o viceversa)
    for cmp_node in ast.find_all((exp.EQ, exp.NEQ, exp.GT, exp.GTE, exp.LT, exp.LTE)):
        pares = [(cmp_node.this, cmp_node.expression), (cmp_node.expression, cmp_node.this)]
        for nodo_col, nodo_lit in pares:
            if isinstance(nodo_col, exp.Column) and isinstance(nodo_lit, exp.Literal):
                t_pref = nodo_col.table.lower() if nodo_col.table else None
                tipo_col = columnas_validas.get((t_pref, nodo_col.name.lower()))
                if tipo_col == "NUMERIC" and nodo_lit.is_string:
                    return {
                        "valido_estandar": False,
                        "tipo_fallo": "SEMANTICO",
                        "detalle": f"Incompatibilidad de tipos: columna numérica '{nodo_col.name}' comparada con texto.",
                    }
                if tipo_col == "TEXT" and nodo_lit.is_number:
                    return {
                        "valido_estandar": False,
                        "tipo_fallo": "SEMANTICO",
                        "detalle": f"Incompatibilidad de tipos: columna de texto '{nodo_col.name}' comparada con número.",
                    }

    return {"valido_estandar": True, "tipo_fallo": None, "detalle": None}


def ejecutar_en_motor(db_id: str, database_dir: Path, query_sql: str, esquema_ddl: str = "") -> dict:
    """
    Primero valida estáticamente con sqlglot (si se entrega DDL) y luego ejecuta
    la consulta sobre la base de datos SQLite de Spider para capturar filas o errores.
    """
    if esquema_ddl:
        check_estandar = validar_sql_estandar(query_sql, db_id, esquema_ddl)
        if not check_estandar["valido_estandar"]:
            return {
                "estado": "ERROR_ESTANDAR_SQL",
                "tipo_fallo_estandar": check_estandar["tipo_fallo"],
                "mensaje": check_estandar["detalle"],
                "columnas": [],
                "filas": [],
                "total_filas_obtenidas": 0,
            }

    sqlite_path = database_dir / db_id / f"{db_id}.sqlite"
    if not sqlite_path.exists():
        return {
            "estado": "ERROR_INFRA",
            "mensaje": f"Archivo SQLite no encontrado en {sqlite_path}",
            "columnas": [],
            "filas": [],
            "total_filas_obtenidas": 0,
        }

    conn = None
    try:
        conn = sqlite3.connect(sqlite_path)
        cursor = conn.cursor()
        clean_query = query_sql.strip().rstrip(";")
        cursor.execute(clean_query)
        rows = cursor.fetchall()
        columns = [desc[0] for desc in cursor.description] if cursor.description else []

        return {
            "estado": "EXITO",
            "mensaje": None,
            "columnas": columns,
            "filas": rows[:10],
            "total_filas_obtenidas": len(rows),
        }
    except Exception as e:
        return {
            "estado": "ERROR_MOTOR",
            "mensaje": str(e),
            "columnas": [],
            "filas": [],
            "total_filas_obtenidas": 0,
        }
    finally:
        if conn:
            conn.close()


# =========================================================================
# 4. GENERACIÓN DE VARIANTES ERRÓNEAS CON EL LLM LOCAL
# =========================================================================
def solicitar_variante_llm(
    client: OpenAI,
    modelo_local: str,
    descripciones_base: dict[str, str],
    esquema_ddl: str,
    enunciado: str,
    consulta_correcta: str,
    lista_errores: list[str],
) -> dict:
    """
    Le pide al modelo generador que inyecte una combinación específica de errores
    (1, 2 o 3 categorías de Taipalus) y devuelva un JSON con la consulta rota y su explicación.
    """
    directivas_errores = "\n".join(
        f"• CATEGORÍA [{err}]:\n  - Definición: {descripciones_base[err]}"
        for err in lista_errores
    )
    etiqueta_categoria = " + ".join(lista_errores)

    prompt = f"""Eres un experto evaluador pedagógico de bases de datos relacionales y diseño de benchmarks SQL estándar (ANSI-SQL).

### CONTEXTO DEL ESQUEMA (DDL):
{esquema_ddl}

### ENUNCIADO DEL PROBLEMA:
"{enunciado}"

### CONSULTA SQL CORRECTA (CANÓNICA):
{consulta_correcta}

### TAREA:
Genera una versión ERRÓNEA de la consulta SQL correcta introduciendo SIMULTÁNEAMENTE las siguientes fallas bajo reglas de SQL estándar:
{directivas_errores}

### REGLAS TAXONÓMICAS:
1. INDEPENDENCIA Y COEXISTENCIA:
  - Si se solicita SINTÁCTICO: Asegura que el fallo impida el parseo en SQL estándar (e.g., error gramatical, palabra clave mal escrita o HAVING sin GROUP BY).
  - Si se solicita SEMÁNTICO: Altera la consulta para que viole el DDL o las reglas semánticas estándar (e.g., columna o tabla inexistente, violación de ONLY_FULL_GROUP_BY, agregación en WHERE o incompatibilidad estricta de tipos).
  - Si se solicita CONCEPTUAL: Altera la lógica relacional o los filtros de modo que no responda al enunciado, pero ASEGÚRATE de que sea 100% válida sintáctica y semánticamente en SQL estándar y ejecutable.
  - Si es MULTI-ETIQUETA (2 o 3 errores): NO enmascares un error dentro de otro en la misma palabra. Coloca cada falla en cláusulas o partes distintas de la consulta.

2. FORMATO DE RESPUESTA:
   Responde ÚNICAMENTE un objeto JSON válido, claro y conciso (máximo 3 oraciones en el diagnóstico) con esta estructura exacta:
{{
  "consulta_erronea": "<sentencia SQL con los errores inyectados>",
  "descripcion_error": "<resumen breve de las fallas introducidas>",
  "diagnostico_detallado": "<explicación pedagógica concisa contrastando contra el DDL, el estándar SQL y el enunciado>"
}}"""

    # Usamos reasoning_effort="low" y max_tokens alto para que el modelo no agote
    # su presupuesto pensando y deje el JSON final truncado o vacío
    response = client.chat.completions.create(
        model=modelo_local,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.4,
        max_tokens=8192,
        reasoning_effort="low",
        response_format={"type": "json_object"},
    )

    contenido = response.choices[0].message.content
    if not contenido or not contenido.strip():
        raise ValueError("El modelo devolvió contenido vacío (agotó tokens en razonamiento).")

    data = json.loads(contenido)
    data["categoria_error"] = etiqueta_categoria
    return data


# =========================================================================
# 5. PLANIFICACIÓN DE CUOTAS (750 VARIANTES ERRÓNEAS + 250 CORRECTAS)
# =========================================================================
def construir_plan_generacion() -> defaultdict:
    """
    Reparte exactamente 3 combinaciones de error por cada una de las 250 semillas
    para cumplir con la distribución experimental:
- 300 errores simples (100 Sintácticos, 100 Semánticos, 100 Conceptuales)
- 300 errores dobles (100 de cada par posible)
- 150 errores triples (las 3 categorías simultáneas)
    """
    unitarios = [["SEMANTICO"]] * 100 + [["SINTACTICO"]] * 100 + [["CONCEPTUAL"]] * 100
    dobles = (
        [["SEMANTICO", "SINTACTICO"]] * 100
        + [["SEMANTICO", "CONCEPTUAL"]] * 100
        + [["SINTACTICO", "CONCEPTUAL"]] * 100
    )
    triples = [["SEMANTICO", "SINTACTICO", "CONCEPTUAL"]] * 150

    random.shuffle(unitarios)
    random.shuffle(dobles)
    random.shuffle(triples)

    plan_por_semilla = defaultdict(list)

    # Las primeras 150 semillas reciben: 1 error simple + 1 doble + 1 triple
    for i in range(150):
        plan_por_semilla[i].append(unitarios.pop())
        plan_por_semilla[i].append(dobles.pop())
        plan_por_semilla[i].append(triples.pop())

    # Las 100 semillas restantes reciben: 1 simple + 1 doble + (1 simple o 1 doble alternado)
    for i in range(150, 250):
        plan_por_semilla[i].append(unitarios.pop())
        plan_por_semilla[i].append(dobles.pop())
        if i % 2 == 0:
            plan_por_semilla[i].append(unitarios.pop())
        else:
            plan_por_semilla[i].append(dobles.pop())

    return plan_por_semilla


# =========================================================================
# 6. PIPELINE PRINCIPAL CON SOPORTE DE REANUDACIÓN
# =========================================================================
def generate_synthetic_dataset(
    input_file: Path = DEFAULT_INPUT_FILE,
    output_file: Path = DEFAULT_OUTPUT_FILE,
    database_dir: Path = DEFAULT_DATABASE_DIR,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    modelo_local: str = DEFAULT_MODELO_LOCAL,
) -> None:
    print(f"Cargando consultas semilla desde: {input_file}")
    if not input_file.exists():
        raise FileNotFoundError(f"No se encontró el archivo de entrada: {input_file}")

    client = OpenAI(base_url=f"{ollama_url}/v1", api_key="ollama")

    with input_file.open("r", encoding="utf-8") as f:
        casos_correctos = [json.loads(line) for line in f if line.strip()]

    total_semillas = len(casos_correctos)
    total_esperado = total_semillas * 4

    plan_asignado = construir_plan_generacion()
    output_file.parent.mkdir(parents=True, exist_ok=True)

    # Si el script se interrumpió antes, rescatamos solo las semillas que alcanzaron
    # a completar sus 4 registros para no dejar grupos incompletos en el JSONL
    semillas_completadas = set()
    global_id = 1
    total_escritos = 0

    if output_file.exists():
        registros_por_seed = defaultdict(list)
        with output_file.open("r", encoding="utf-8") as f_prev:
            for linea in f_prev:
                if linea.strip():
                    reg = json.loads(linea)
                    registros_por_seed[reg["seed_id"]].append(reg)

        registros_validos = []
        for sid, regs in registros_por_seed.items():
            if len(regs) >= 4:
                semillas_completadas.add(sid)
                registros_validos.extend(regs[:4])

        with output_file.open("w", encoding="utf-8") as f_clean:
            for reg in registros_validos:
                f_clean.write(json.dumps(reg, ensure_ascii=False) + "\n")
                total_escritos += 1
                global_id = max(global_id, reg["id"] + 1)

        if total_escritos > 0:
            print(
                f"Reanudando ejecución limpia: {total_escritos} registros previos "
                f"({len(semillas_completadas)} semillas completas)."
            )

    conectar_y_cargar_modelo(ollama_url, modelo_local)
    tiempo_inicio = time.time()
    fallos_totales = 0

    try:
        mostrar_barra_progreso(total_escritos, total_esperado, tiempo_inicio, len(semillas_completadas), total_semillas)
        with output_file.open("a", encoding="utf-8") as f_out:
            for idx_semilla, item in enumerate(casos_correctos):
                seed_id = item["id"]
                if seed_id in semillas_completadas:
                    continue

                db_id = item["base_de_datos"]
                dificultad = item["dificultad"]
                enunciado = item["enunciado del problema"]
                esquema_ddl = item["esquema de base de datos"]
                sql_correcto = item["consulta sql correcta"]

                resultado_sql_correcto = ejecutar_en_motor(db_id, database_dir, sql_correcto)

                # 1) Guardamos el caso de control positivo (25% del dataset final)
                instancia_valida = {
                    "id": global_id,
                    "seed_id": seed_id,
                    "base_de_datos": db_id,
                    "dificultad": dificultad,
                    "enunciado": enunciado,
                    "esquema_ddl": esquema_ddl,
                    "consulta_evaluada": sql_correcto,
                    "resultado_consulta_evaluada": resultado_sql_correcto,
                    "consulta_correcta": sql_correcto,
                    "resultado_consulta_correcta": resultado_sql_correcto,
                    "es_valida": True,
                    "categoria_error": "NONE",
                    "descripcion_error": "La consulta es sintáctica y semánticamente correcta.",
                    "diagnostico_detallado": (
                        "La consulta cumple con todas las reglas gramaticales y es "
                        "totalmente coherente con el esquema relacional provisto."
                    ),
                }
                f_out.write(json.dumps(instancia_valida, ensure_ascii=False) + "\n")
                f_out.flush()
                global_id += 1
                total_escritos += 1
                mostrar_barra_progreso(total_escritos, total_esperado, tiempo_inicio, idx_semilla + 1, total_semillas)

                # 2) Generamos y validamos las 3 variantes erróneas asignadas a esta semilla
                tareas_semilla = plan_asignado[idx_semilla]

                for lista_err in tareas_semilla:
                    intento = 0
                    generacion_exitosa = False

                    while intento < 5 and not generacion_exitosa:
                        intento += 1
                        try:
                            sintetico = solicitar_variante_llm(
                                client=client,
                                modelo_local=modelo_local,
                                descripciones_base=DESCRIPCIONES_TAXONOMIA,
                                esquema_ddl=esquema_ddl,
                                enunciado=enunciado,
                                consulta_correcta=sql_correcto,
                                lista_errores=lista_err,
                            )
                            sql_erroneo = sintetico.get("consulta_erronea", "").strip()

                            # Rechazamos si el modelo devolvió exactamente la misma consulta
                            if not sql_erroneo or sql_erroneo == sql_correcto.strip():
                                continue

                            # Validamos la consulta generada con sqlglot + SQLite
                            resultado_evaluada = ejecutar_en_motor(db_id, database_dir, sql_erroneo, esquema_ddl)

                            # Si pedimos error sintáctico o semántico, el motor/AST debe fallar
                            if "SINTACTICO" in lista_err or "SEMANTICO" in lista_err:
                                if resultado_evaluada["estado"] == "EXITO":
                                    continue
                                if len(lista_err) == 1 and resultado_evaluada["estado"] == "ERROR_ESTANDAR_SQL":
                                    if resultado_evaluada.get("tipo_fallo_estandar") != lista_err[0]:
                                        continue

                            # Si pedimos error conceptual puro, debe compilar y correr bien,
                            # pero devolver filas diferentes a la consulta correcta
                            if lista_err == ["CONCEPTUAL"]:
                                if resultado_evaluada["estado"] != "EXITO":
                                    continue
                                if (
                                    resultado_sql_correcto["estado"] == "EXITO"
                                    and resultado_evaluada["filas"] == resultado_sql_correcto["filas"]
                                    and resultado_evaluada["total_filas_obtenidas"]
                                    == resultado_sql_correcto["total_filas_obtenidas"]
                                ):
                                    continue

                            instancia_error = {
                                "id": global_id,
                                "seed_id": seed_id,
                                "base_de_datos": db_id,
                                "dificultad": dificultad,
                                "enunciado": enunciado,
                                "esquema_ddl": esquema_ddl,
                                "consulta_evaluada": sql_erroneo,
                                "resultado_consulta_evaluada": resultado_evaluada,
                                "consulta_correcta": sql_correcto,
                                "resultado_consulta_correcta": resultado_sql_correcto,
                                "es_valida": False,
                                "categoria_error": sintetico["categoria_error"],
                                "descripcion_error": sintetico.get("descripcion_error", ""),
                                "diagnostico_detallado": sintetico.get("diagnostico_detallado", ""),
                            }

                            f_out.write(json.dumps(instancia_error, ensure_ascii=False) + "\n")
                            f_out.flush()
                            global_id += 1
                            total_escritos += 1
                            generacion_exitosa = True
                            mostrar_barra_progreso(
                                total_escritos, total_esperado, tiempo_inicio, idx_semilla + 1, total_semillas
                            )

                        except Exception as e:
                            sys.stdout.write(f"\nAviso en semilla {seed_id} {lista_err} (intento {intento}): {e}\n")
                            mostrar_barra_progreso(
                                total_escritos, total_esperado, tiempo_inicio, idx_semilla + 1, total_semillas
                            )
                            time.sleep(1.0)

                    if not generacion_exitosa:
                        fallos_totales += 1
                        sys.stdout.write(
                            f"\nALERTA: Se agotaron los reintentos para la semilla {seed_id} con error {lista_err}\n"
                        )
                        mostrar_barra_progreso(
                            total_escritos, total_esperado, tiempo_inicio, idx_semilla + 1, total_semillas
                        )

        print("\n\nProceso finalizado exitosamente.")
        print(f"Dataset exportado en: {output_file}")
        print(f"Total de registros generados: {total_escritos} (Fallos agotados: {fallos_totales})")

    finally:
        # Nos aseguramos de liberar la GPU aunque ocurra un Ctrl+C o una excepción
        liberar_vram_modelo(ollama_url, modelo_local)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Genera el dataset sintético de 1.000 instancias vía Ollama.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_FILE, help="Archivo JSONL de semillas correctas.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_FILE, help="Archivo JSONL de salida.")
    parser.add_argument("--db-dir", type=Path, default=DEFAULT_DATABASE_DIR, help="Carpeta database/ de Spider.")
    parser.add_argument("--ollama-url", type=str, default=DEFAULT_OLLAMA_URL, help="URL del servidor Ollama.")
    parser.add_argument("--model", type=str, default=DEFAULT_MODELO_LOCAL, help="Nombre del modelo en Ollama.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    generate_synthetic_dataset(
        input_file=args.input,
        output_file=args.output,
        database_dir=args.db_dir,
        ollama_url=args.ollama_url,
        modelo_local=args.model,
    )