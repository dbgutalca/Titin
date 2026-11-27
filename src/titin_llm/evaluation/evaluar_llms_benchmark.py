"""
Módulo de Evaluación Experimental de Modelos LLM Locales (Ollama)
sobre el Benchmark de Diagnóstico SQL ('dataset_test.jsonl').

Ejecuta 4 experimentos por cada modelo configurado:
  A. Detección de alucinaciones (Falsos positivos sobre consultas válidas).
  B. Clasificación binaria balanceada (50% válidas / 50% con 1 error).
  C. Clasificación multiclase (consultas con exactamente 1 error: SINTACTICO, SEMANTICO, CONCEPTUAL).
  D. Clasificación multi-etiqueta (consultas con 2 o 3 errores simultáneos).

Exporta métricas detalladas (Accuracy, Precision, Recall, F1) y trazas por instancia
en 'resultados_benchmark_llms.json'.
"""

import os
import re
import sys
import json
import time
import random
import urllib.request
from openai import OpenAI

# =========================================================================
# 1. CONFIGURACIÓN DE MODELOS, RUTAS Y PARÁMETROS DE EVALUACIÓN
# =========================================================================
RANDOM_SEED = 0
random.seed(RANDOM_SEED)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_FILE = os.path.join(BASE_DIR, "dataset_train.jsonl")
TEST_FILE = os.path.join(BASE_DIR, "dataset_test.jsonl")
OUTPUT_JSON = os.path.join(BASE_DIR, "resultados_benchmark_llms.json")

OLLAMA_HOST = "http://localhost:11506"

# Lista completa de modelos instalados en Ollama (ordenados de menor a mayor tamaño)
MODELOS_A_EVALUAR = [
    "llama3.2:1b",
    "llama3.1:8b",
    "qwen3.5:9b",
    "deepseek-r1:14b",
    "qwen2.5-coder:14b",
    "qwen3:14b",
    "gemma3:27b",
    "qwen3.8:27b",
    "qwen3:30b",
    "qwen3-coder:30b",
    "qwen3:32b",
]

# Si es True, incluye 3 ejemplos de referencia extraídos de dataset_train.jsonl en el prompt
USAR_FEW_SHOT_DE_TRAIN = False

CLASES_ERROR = ["SINTACTICO", "SEMANTICO", "CONCEPTUAL"]

client = OpenAI(
    base_url=f"{OLLAMA_HOST}/v1",
    api_key="ollama"
)


# =========================================================================
# 2. GESTIÓN DE OLLAMA Y MEMORIA VRAM POR MODELO
# =========================================================================
def verificar_modelos_disponibles() -> list[str]:
    """Consulta los modelos instalados en el servidor Ollama local."""
    try:
        with urllib.request.urlopen(f"{OLLAMA_HOST}/api/tags", timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return [m["name"] for m in data.get("models", [])]
    except Exception as e:
        raise RuntimeError(f"No se pudo conectar a Ollama en {OLLAMA_HOST}: {e}") from e


def cargar_modelo_vram(modelo: str) -> None:
    """Precarga el modelo en GPU antes de iniciar sus pruebas."""
    print(f"\nCargando '{modelo}' en VRAM...")
    payload = json.dumps({"model": modelo, "keep_alive": "30m"}).encode("utf-8")
    req = urllib.request.Request(
        f"{OLLAMA_HOST}/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    with urllib.request.urlopen(req, timeout=240) as resp:
        resp.read()


def liberar_modelo_vram(modelo: str) -> None:
    """Descarga el modelo de GPU al finalizar sus 4 experimentos."""
    print(f"\nLiberando VRAM de '{modelo}'...")
    try:
        payload = json.dumps({"model": modelo, "keep_alive": 0}).encode("utf-8")
        req = urllib.request.Request(
            f"{OLLAMA_HOST}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST"
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            resp.read()
    except Exception as e:
        print(f"Aviso liberando VRAM de {modelo}: {e}")


# =========================================================================
# 3. CONSTRUCCIÓN DE SUBCONJUNTOS EXPERIMENTALES (A, B, C, D)
# =========================================================================
def cargar_jsonl(ruta: str) -> list[dict]:
    if not os.path.exists(ruta):
        raise FileNotFoundError(f"Archivo no encontrado: {ruta}")
    with open(ruta, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def extraer_etiquetas_reales(reg: dict) -> list[str]:
    if reg["es_valida"] or reg["categoria_error"] == "NONE":
        return []
    return [c.strip() for c in reg["categoria_error"].split("+") if c.strip() in CLASES_ERROR]


def preparar_subconjuntos_experimentos(test_data: list[dict]) -> dict[str, list[dict]]:
    """
    Construye los 4 subconjuntos experimentales a partir de dataset_test.jsonl:
      - exp_a_alucinaciones: 100% consultas válidas (es_valida == True)
      - exp_b_binario: 50% válidas + 50% con exactamente 1 error (balanceado)
      - exp_c_multiclase: 100% consultas con exactamente 1 error
      - exp_d_multietiqueta: 100% consultas con 2 o 3 errores
    """
    validas = [r for r in test_data if len(extraer_etiquetas_reales(r)) == 0]
    un_error = [r for r in test_data if len(extraer_etiquetas_reales(r)) == 1]
    multi_error = [r for r in test_data if len(extraer_etiquetas_reales(r)) >= 2]

    rng = random.Random(RANDOM_SEED)
    por_clase = {c: [r for r in un_error if extraer_etiquetas_reales(r) == [c]] for c in CLASES_ERROR}
    for c in CLASES_ERROR:
        rng.shuffle(por_clase[c])

    muestra_un_error = []
    idx = 0
    while len(muestra_un_error) < min(len(validas), len(un_error)):
        clase_actual = CLASES_ERROR[idx % len(CLASES_ERROR)]
        if por_clase[clase_actual]:
            muestra_un_error.append(por_clase[clase_actual].pop())
        idx += 1

    exp_b = validas + muestra_un_error
    rng.shuffle(exp_b)

    return {
        "exp_a_alucinaciones": validas,
        "exp_b_binario": exp_b,
        "exp_c_multiclase": un_error,
        "exp_d_multietiqueta": multi_error,
    }


def construir_bloque_few_shot(train_data: list[dict]) -> str:
    """Extrae ejemplos breves de dataset_train.jsonl si USAR_FEW_SHOT_DE_TRAIN es True."""
    if not USAR_FEW_SHOT_DE_TRAIN or not train_data:
        return ""
    ej_valido = next((r for r in train_data if r["es_valida"]), None)
    ej_sem = next((r for r in train_data if r["categoria_error"] == "SEMANTICO"), None)
    ej_multi = next((r for r in train_data if r["categoria_error"] == "SINTACTICO + CONCEPTUAL"), None)

    bloque = "\n### EJEMPLOS DE REFERENCIA (DEL CONJUNTO DE ENTRENAMIENTO):\n"
    for ej in [ej_valido, ej_sem, ej_multi]:
        if ej:
            salida_ej = {
                "tiene_error": not ej["es_valida"],
                "errores_detectados": extraer_etiquetas_reales(ej),
                "justificacion": ej["descripcion_error"]
            }
            bloque += (
                f"- Enunciado: {ej['enunciado']}\n"
                f"  SQL: {ej['consulta_evaluada']}\n"
                f"  Respuesta esperada: {json.dumps(salida_ej, ensure_ascii=False)}\n"
            )
    return bloque


# =========================================================================
# 4. PARSEO ROBUSTO E INFERENCIA POR EXPERIMENTO
# =========================================================================
def extraer_json_limpio(texto_raw: str) -> dict:
    """Elimina trazas <think>...</think> o bloques Markdown antes de parsear el JSON."""
    if not texto_raw or not texto_raw.strip():
        raise ValueError("Respuesta vacía del modelo.")
    limpio = re.sub(r"<think>.*?</think>", "", texto_raw, flags=re.DOTALL).strip()
    limpio = re.sub(r"^```(?:json)?\s*|\s*```$", "", limpio, flags=re.IGNORECASE).strip()
    inicio = limpio.find("{")
    fin = limpio.rfind("}")
    if inicio != -1 and fin != -1 and fin > inicio:
        limpio = limpio[inicio:fin + 1]
    return json.loads(limpio)


def evaluar_instancia_llm(
    modelo: str,
    reg: dict,
    modo_experimento: str,
    bloque_few_shot: str = ""
) -> tuple[dict, float]:
    """
    Consulta al LLM local sobre una instancia SQL y devuelve la predicción parseada
    junto con la latencia en segundos.
    """
    instruccion_tarea = {
        "exp_a_alucinaciones": (
            "Evalúa si la consulta SQL tiene algún error (sintáctico, semántico contra el DDL o conceptual respecto al enunciado). "
            "Si la consulta es correcta, responde tiene_error=false y errores_detectados=[]."
        ),
        "exp_b_binario": (
            "Determina si la consulta SQL es completamente correcta (tiene_error=false) o si contiene algún error "
            "sintáctico, semántico o conceptual (tiene_error=true)."
        ),
        "exp_c_multiclase": (
            "La consulta SQL contiene EXACTAMENTE UN tipo de error entre: 'SINTACTICO', 'SEMANTICO' o 'CONCEPTUAL'. "
            "Identifica cuál de las tres categorías corresponde."
        ),
        "exp_d_multietiqueta": (
            "La consulta SQL contiene MÚLTIPLES errores simultáneos (2 o 3 categorías distintas entre 'SINTACTICO', 'SEMANTICO' y 'CONCEPTUAL'). "
            "Analiza toda la consulta de forma exhaustiva para detectar TODAS las categorías presentes, incluso si un fallo sintáctico coexiste con uno semántico o conceptual."
        ),
    }[modo_experimento]

    prompt = f"""Eres un auditor experto en bases de datos relacionales y estándar ANSI-SQL.

### DEFINICIONES TAXONÓMICAS:
- SINTACTICO: Error gramatical que impide el parseo ANSI-SQL (palabras clave mal escritas, comas/paréntesis erróneos, orden de cláusulas ilegal, HAVING sin GROUP BY).
- SEMANTICO: Sintaxis válida, pero viola el esquema DDL o reglas semánticas ANSI-SQL (tabla/columna inexistente, violación de ONLY_FULL_GROUP_BY, agregación en WHERE, incompatibilidad de tipos).
- CONCEPTUAL: Sintaxis y semántica válidas en SQL estándar, pero la lógica relacional no resuelve la intención del enunciado (JOIN incorrecto, filtros/operadores erróneos, agrupación o agregación equivocada, ordenamiento invertido).
{bloque_few_shot}
### CONTEXTO DEL ESQUEMA (DDL):
{reg['esquema_ddl']}

### ENUNCIADO DEL PROBLEMA:
"{reg['enunciado']}"

### CONSULTA SQL A AUDITAR:
{reg['consulta_evaluada']}

### INSTRUCCIÓN:
{instruccion_tarea}

Responde ÚNICAMENTE un objeto JSON válido, directo y conciso con esta estructura exacta:
{{
  "tiene_error": true o false,
  "errores_detectados": ["lista con cero o más elementos de: SINTACTICO, SEMANTICO, CONCEPTUAL"],
  "justificacion": "breve explicación técnica en máximo 2 oraciones"
}}"""

    t0 = time.time()
    for intento in range(3):
        try:
            resp = client.chat.completions.create(
                model=modelo,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=8192,
                response_format={"type": "json_object"}
            )
            latencia = time.time() - t0
            contenido = resp.choices[0].message.content or ""
            data = extraer_json_limpio(contenido)

            tiene_error = bool(data.get("tiene_error", False))
            crudos = data.get("errores_detectados", [])
            if isinstance(crudos, str):
                crudos = [crudos]
            limpios = []
            for item in crudos:
                norm = str(item).upper().strip()
                if "SINT" in norm:
                    limpios.append("SINTACTICO")
                elif "SEMAN" in norm:
                    limpios.append("SEMANTICO")
                elif "CONCEP" in norm:
                    limpios.append("CONCEPTUAL")

            limpios = list(dict.fromkeys(limpios))
            if limpios and not tiene_error:
                tiene_error = True

            return {
                "tiene_error": tiene_error,
                "errores_detectados": limpios,
                "justificacion": str(data.get("justificacion", "")),
                "parse_ok": True
            }, latencia

        except Exception as e:
            if intento == 2:
                return {
                    "tiene_error": False,
                    "errores_detectados": [],
                    "justificacion": f"Error de inferencia/JSON: {e}",
                    "parse_ok": False
                }, time.time() - t0
            time.sleep(1.0)


# =========================================================================
# 5. CÁLCULO DE MÉTRICAS (ACCURACY, PRECISION, RECALL, F1)
# =========================================================================
def div_segura(num: float, den: float) -> float:
    return round(num / den, 4) if den > 0 else 0.0


def calcular_f1(prec: float, rec: float) -> float:
    return round((2 * prec * rec) / (prec + rec), 4) if (prec + rec) > 0 else 0.0


def metricas_exp_a_alucinaciones(registros_eval: list[dict]) -> dict:
    """
    Todos los casos reales son negativos (sin error: y_true = 0).
      - Verdadero Negativo (TN): predice sin error (tiene_error == False).
      - Falso Positivo (FP / Alucinación): predice error (tiene_error == True).
    """
    n = len(registros_eval)
    tn = sum(1 for r in registros_eval if not r["pred"]["tiene_error"])
    fp = n - tn

    acc = div_segura(tn, n)
    prec_sin_error = 1.0 if tn > 0 else 0.0
    rec_sin_error = acc
    f1_sin_error = calcular_f1(prec_sin_error, rec_sin_error)

    return {
        "total_instancias": n,
        "verdaderos_negativos_correctos": tn,
        "falsos_positivos_alucinados": fp,
        "tasa_alucinacion": div_segura(fp, n),
        "accuracy": acc,
        "precision": prec_sin_error,
        "recall": rec_sin_error,
        "f1": f1_sin_error,
    }


def metricas_exp_b_binario(registros_eval: list[dict]) -> dict:
    """Clasificación binaria: clase positiva (1) = tiene error, negativa (0) = válida."""
    tp = fp = tn = fn = 0
    for r in registros_eval:
        y_true = len(r["real"]) > 0
        y_pred = r["pred"]["tiene_error"]
        if y_true and y_pred:
            tp += 1
        elif not y_true and y_pred:
            fp += 1
        elif not y_true and not y_pred:
            tn += 1
        else:
            fn += 1

    n = len(registros_eval)
    acc = div_segura(tp + tn, n)
    prec = div_segura(tp, tp + fp)
    rec = div_segura(tp, tp + fn)
    f1 = calcular_f1(prec, rec)

    return {
        "total_instancias": n,
        "matriz_confusion": {"TP": tp, "FP": fp, "TN": tn, "FN": fn},
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
    }


def metricas_exp_c_multiclase(registros_eval: list[dict]) -> dict:
    """Clasificación multiclase de 1 error entre SINTACTICO, SEMANTICO y CONCEPTUAL."""
    n = len(registros_eval)
    correctos = 0
    por_clase = {}

    for c in CLASES_ERROR:
        tp = fp = fn = 0
        for r in registros_eval:
            y_true = r["real"][0]
            y_pred = r["pred"]["errores_detectados"][0] if r["pred"]["errores_detectados"] else "NONE"
            if y_true == c and y_pred == c:
                tp += 1
            elif y_true != c and y_pred == c:
                fp += 1
            elif y_true == c and y_pred != c:
                fn += 1

        prec_c = div_segura(tp, tp + fp)
        rec_c = div_segura(tp, tp + fn)
        f1_c = calcular_f1(prec_c, rec_c)
        por_clase[c] = {
            "soporte": tp + fn,
            "precision": prec_c,
            "recall": rec_c,
            "f1": f1_c,
        }

    for r in registros_eval:
        y_true = r["real"][0]
        y_pred = r["pred"]["errores_detectados"][0] if r["pred"]["errores_detectados"] else "NONE"
        if y_true == y_pred:
            correctos += 1

    acc = div_segura(correctos, n)
    macro_prec = round(sum(por_clase[c]["precision"] for c in CLASES_ERROR) / len(CLASES_ERROR), 4)
    macro_rec = round(sum(por_clase[c]["recall"] for c in CLASES_ERROR) / len(CLASES_ERROR), 4)
    macro_f1 = round(sum(por_clase[c]["f1"] for c in CLASES_ERROR) / len(CLASES_ERROR), 4)

    return {
        "total_instancias": n,
        "accuracy": acc,
        "precision": macro_prec,
        "recall": macro_rec,
        "f1": macro_f1,
        "detalle_por_clase": por_clase,
    }


def metricas_exp_d_multietiqueta(registros_eval: list[dict]) -> dict:
    """Clasificación multi-etiqueta (2 o 3 errores simultáneos)."""
    n = len(registros_eval)
    exact_matches = 0
    tp_micro = fp_micro = fn_micro = 0
    por_clase = {}

    for r in registros_eval:
        if set(r["real"]) == set(r["pred"]["errores_detectados"]):
            exact_matches += 1

    for c in CLASES_ERROR:
        tp = fp = fn = 0
        for r in registros_eval:
            en_true = c in r["real"]
            en_pred = c in r["pred"]["errores_detectados"]
            if en_true and en_pred:
                tp += 1
            elif not en_true and en_pred:
                fp += 1
            elif en_true and not en_pred:
                fn += 1

        tp_micro += tp
        fp_micro += fp
        fn_micro += fn

        prec_c = div_segura(tp, tp + fp)
        rec_c = div_segura(tp, tp + fn)
        f1_c = calcular_f1(prec_c, rec_c)
        por_clase[c] = {
            "soporte": tp + fn,
            "precision": prec_c,
            "recall": rec_c,
            "f1": f1_c,
        }

    subset_acc = div_segura(exact_matches, n)
    micro_prec = div_segura(tp_micro, tp_micro + fp_micro)
    micro_rec = div_segura(tp_micro, tp_micro + fn_micro)
    micro_f1 = calcular_f1(micro_prec, micro_rec)

    macro_prec = round(sum(por_clase[c]["precision"] for c in CLASES_ERROR) / len(CLASES_ERROR), 4)
    macro_rec = round(sum(por_clase[c]["recall"] for c in CLASES_ERROR) / len(CLASES_ERROR), 4)
    macro_f1 = round(sum(por_clase[c]["f1"] for c in CLASES_ERROR) / len(CLASES_ERROR), 4)

    return {
        "total_instancias": n,
        "accuracy": subset_acc,
        "precision": micro_prec,
        "recall": micro_rec,
        "f1": micro_f1,
        "macro_metrics": {
            "precision": macro_prec,
            "recall": macro_rec,
            "f1": macro_f1,
        },
        "detalle_por_clase": por_clase,
    }


# =========================================================================
# 6. ORQUESTADOR PRINCIPAL DE EVALUACIÓN
# =========================================================================
def main() -> None:
    instalados = verificar_modelos_disponibles()
    print(f"Modelos disponibles en Ollama ({OLLAMA_HOST}): {instalados}")

    faltantes = [m for m in MODELOS_A_EVALUAR if m not in instalados]
    if faltantes:
        raise ValueError(
            f"Los siguientes modelos configurados no están descargados en Ollama: {faltantes}. "
            "Descárgalos con 'ollama pull <modelo>' antes de ejecutar."
        )

    train_data = cargar_jsonl(TRAIN_FILE) if os.path.exists(TRAIN_FILE) else []
    test_data = cargar_jsonl(TEST_FILE)

    subconjuntos = preparar_subconjuntos_experimentos(test_data)
    bloque_few_shot = construir_bloque_few_shot(train_data)

    print("\nSubconjuntos preparados desde dataset_test.jsonl:")
    for nombre, lista in subconjuntos.items():
        print(f"  • {nombre:<22}: {len(lista)} instancias")

    # Soporte de reanudación si ya existe un archivo parcial previo
    if os.path.exists(OUTPUT_JSON):
        with open(OUTPUT_JSON, "r", encoding="utf-8") as f_prev:
            resultados_globales = json.load(f_prev)
        resultados_globales["metadata"]["modelos_evaluados"] = MODELOS_A_EVALUAR
    else:
        resultados_globales = {
            "metadata": {
                "dataset_test": os.path.basename(TEST_FILE),
                "total_registros_test": len(test_data),
                "usar_few_shot_de_train": USAR_FEW_SHOT_DE_TRAIN,
                "random_seed": RANDOM_SEED,
                "modelos_evaluados": MODELOS_A_EVALUAR,
            },
            "resultados_por_modelo": {}
        }

    calculadores = {
        "exp_a_alucinaciones": metricas_exp_a_alucinaciones,
        "exp_b_binario": metricas_exp_b_binario,
        "exp_c_multiclase": metricas_exp_c_multiclase,
        "exp_d_multietiqueta": metricas_exp_d_multietiqueta,
    }

    for idx_m, modelo in enumerate(MODELOS_A_EVALUAR, start=1):
        if modelo in resultados_globales["resultados_por_modelo"] and len(resultados_globales["resultados_por_modelo"][modelo]) == 4:
            print(f"\n[{idx_m}/{len(MODELOS_A_EVALUAR)}] Saltando '{modelo}' (ya evaluado en {OUTPUT_JSON}).")
            continue

        print("\n" + "=" * 76)
        print(f"[{idx_m}/{len(MODELOS_A_EVALUAR)}] EVALUANDO MODELO: {modelo}")
        print("=" * 76)

        cargar_modelo_vram(modelo)
        resultados_modelo = {}

        try:
            for nombre_exp, instancias in subconjuntos.items():
                print(f"\n  -> Ejecutando {nombre_exp} ({len(instancias)} casos)...")
                evaluaciones = []
                latencias = []

                for i, reg in enumerate(instancias, start=1):
                    pred, lat = evaluar_instancia_llm(modelo, reg, nombre_exp, bloque_few_shot)
                    latencias.append(lat)
                    evaluaciones.append({
                        "id": reg["id"],
                        "seed_id": reg["seed_id"],
                        "base_de_datos": reg["base_de_datos"],
                        "dificultad": reg["dificultad"],
                        "real": extraer_etiquetas_reales(reg),
                        "pred": pred,
                        "latencia_seg": round(lat, 3),
                    })
                    sys.stdout.write(f"\r     Progreso: {i}/{len(instancias)} | Latencia media: {sum(latencias)/len(latencias):.2f}s   ")
                    sys.stdout.flush()

                metricas = calculadores[nombre_exp](evaluaciones)
                metricas["latencia_promedio_seg"] = round(sum(latencias) / len(latencias), 3) if latencias else 0.0

                resultados_modelo[nombre_exp] = {
                    "metricas": metricas,
                    "predicciones": evaluaciones,
                }

                print(
                    f"\n     [Resumen {nombre_exp}] "
                    f"Accuracy: {metricas['accuracy']:.4f} | "
                    f"Precision: {metricas['precision']:.4f} | "
                    f"Recall: {metricas['recall']:.4f} | "
                    f"F1: {metricas['f1']:.4f}"
                )

            resultados_globales["resultados_por_modelo"][modelo] = resultados_modelo

            with open(OUTPUT_JSON, "w", encoding="utf-8") as f_out:
                json.dump(resultados_globales, f_out, ensure_ascii=False, indent=2)

        finally:
            liberar_modelo_vram(modelo)

    print("\n" + "=" * 76)
    print(f"EVALUACIÓN COMPLETADA ({len(MODELOS_A_EVALUAR)} modelos x 16 métricas).")
    print(f"Resultados exportados en: {OUTPUT_JSON}")
    print("=" * 76)


if __name__ == "__main__":
    main()