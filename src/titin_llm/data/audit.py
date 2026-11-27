"""
Script para auditar la integridad del dataset sintético (dataset_1000_titin.jsonl).

La idea de este script es asegurarnos de que los datos generados mediante self-instruct
estén limpios y bien balanceados antes de entrenar el modelo. Revisa 5 cosas clave:
1. Que el JSONL no tenga líneas corruptas ni campos faltantes.
2. Que estén los 1.000 registros completos (4 variantes por cada una de las 250 semillas).
3. Que se respeten las cuotas de errores de la taxonomía de Taipalus (25% válidas, 30% con 1 error,
   30% con 2 errores y 15% con 3 errores).
4. Que las etiquetas coincidan con lo que realmente pasa al ejecutar la consulta en SQLite.
5. Que los casos marcados con error realmente tengan modificaciones respecto a la consulta correcta.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

# Subimos 3 niveles desde src/titin_llm/data/audit.py para llegar a la raíz del repo (Titin-LLM/)
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_INPUT_SEEDS = PROJECT_ROOT / "data" / "interim" / "dataset_250_correctas.jsonl"
DEFAULT_DATASET_FILE = PROJECT_ROOT / "data" / "processed" / "dataset_1000_titin.jsonl"

# Estructura mínima que debe tener cada instancia del dataset
CAMPOS_OBLIGATORIOS = {
    "id",
    "seed_id",
    "base_de_datos",
    "dificultad",
    "enunciado",
    "esquema_ddl",
    "consulta_evaluada",
    "resultado_consulta_evaluada",
    "consulta_correcta",
    "resultado_consulta_correcta",
    "es_valida",
    "categoria_error",
    "descripcion_error",
    "diagnostico_detallado",
}

# Distribución objetivo definida para los experimentos de detección y co-ocurrencia
CUOTAS_ESPERADAS_CATEGORIA = {
    "NONE": 250,
    "SINTACTICO": 100,
    "SEMANTICO": 100,
    "CONCEPTUAL": 100,
    "SEMANTICO + SINTACTICO": 100,
    "SEMANTICO + CONCEPTUAL": 100,
    "SINTACTICO + CONCEPTUAL": 100,
    "SEMANTICO + SINTACTICO + CONCEPTUAL": 150,
}


def auditar_dataset(
    dataset_file: Path = DEFAULT_DATASET_FILE,
    input_seeds: Path = DEFAULT_INPUT_SEEDS,
) -> bool:
    print("=" * 72)
    print("AUDITORÍA DE INTEGRIDAD DEL DATASET SINTÉTICO SQL")
    print("=" * 72)
    print(f"Archivo auditado : {dataset_file}")
    print(f"Archivo semillas : {input_seeds}")

    if not dataset_file.exists():
        raise FileNotFoundError(f"No se encontró el archivo a auditar: {dataset_file}")

    # 1. Cargamos el JSONL línea por línea para atrapar cualquier error de formato
    registros = []
    errores_json = []
    with dataset_file.open("r", encoding="utf-8") as f:
        for num_linea, linea in enumerate(f, start=1):
            if not linea.strip():
                continue
            try:
                registros.append(json.loads(linea))
            except json.JSONDecodeError as e:
                errores_json.append((num_linea, str(e)))

    print("\n[1] LECTURA Y ESTRUCTURA JSONL")
    print(f"    • Total de registros leídos : {len(registros)} (Esperado: 1000)")
    print(f"    • Líneas JSON corruptas     : {len(errores_json)}")

    # Si hay líneas rotas no tiene sentido seguir revisando el resto
    if errores_json:
        for nl, err in errores_json[:5]:
            print(f"      - Línea {nl}: {err}")
        return False

    # 2. Revisamos esquema, correlativo de IDs y que cada semilla tenga su grupo de 4 casos
    ids_vistos = []
    registros_por_seed = defaultdict(list)
    campos_faltantes = []
    textos_vacios = []
    duplicados_sql_en_error = []

    for reg in registros:
        faltantes = CAMPOS_OBLIGATORIOS - set(reg.keys())
        if faltantes:
            campos_faltantes.append((reg.get("id"), faltantes))

        ids_vistos.append(reg["id"])
        registros_por_seed[reg["seed_id"]].append(reg)

        # Verificamos que el LLM no haya dejado la consulta o el diagnóstico en blanco
        if not str(reg.get("consulta_evaluada", "")).strip() or not str(reg.get("diagnostico_detallado", "")).strip():
            textos_vacios.append(reg["id"])

        # Si el caso está marcado como erróneo, la query no puede ser idéntica a la correcta
        if not reg["es_valida"]:
            if reg["consulta_evaluada"].strip() == reg["consulta_correcta"].strip():
                duplicados_sql_en_error.append(reg["id"])

    ids_esperados = list(range(1, len(registros) + 1))
    # Cada semilla de Spider debe haber generado exactamente 4 registros (1 válida + 3 con errores)
    semillas_incompletas = {sid: len(r) for sid, r in registros_por_seed.items() if len(r) != 4}
    semillas_sin_control = [
        sid for sid, r in registros_por_seed.items() if sum(1 for x in r if x["es_valida"]) != 1
    ]

    print("\n[2] COBERTURA DE SEMILLAS E IDENTIFICADORES")
    print(f"    • Secuencia de IDs (1..{len(registros)}) : {'OK' if ids_vistos == ids_esperados else 'ERROR (IDs desordenados o repetidos)'}")
    print(f"    • Semillas únicas cubiertas  : {len(registros_por_seed)} (Esperado: 250)")
    print(f"    • Semillas != 4 registros    : {len(semillas_incompletas)} {semillas_incompletas if semillas_incompletas else ''}")
    print(f"    • Semillas sin caso válido   : {len(semillas_sin_control)}")
    print(f"    • Registros con campos vacíos: {len(textos_vacios)}")
    print(f"    • Errores idénticos al SQL OK: {len(duplicados_sql_en_error)}")

    # Cruzamos con el archivo original de 250 semillas para confirmar que no se perdió ninguna
    if input_seeds.exists():
        with input_seeds.open("r", encoding="utf-8") as f_s:
            ids_origen = {json.loads(line)["id"] for line in f_s if line.strip()}
        faltan_origen = ids_origen - set(registros_por_seed.keys())
        print(f"    • Semillas origen faltantes  : {len(faltan_origen)}")
    else:
        print(f"    • Aviso: No se encontró {input_seeds.name} para cruzar IDs origen.")

    # 3. Chequeo de balance de clases según nuestra distribución experimental
    conteo_categorias = Counter(r["categoria_error"] for r in registros)
    # Contamos cuántos errores simultáneos tiene cada instancia mirando los '+' en la etiqueta
    conteo_nivel_error = Counter(
        0 if r["es_valida"] else r["categoria_error"].count("+") + 1 for r in registros
    )
    conteo_dificultad = Counter(r["dificultad"] for r in registros)

    print("\n[3] DISTRIBUCIÓN TAXONÓMICA Y CUOTAS")
    print("    • Por nivel de complejidad de error (0, 1, 2, 3):")
    for nivel in sorted(conteo_nivel_error):
        cant = conteo_nivel_error[nivel]
        pct = (cant / len(registros)) * 100
        print(f"      - {nivel} error(es): {cant:4d} ({pct:5.1f}%)")

    print("    • Por subcategoría exacta:")
    desviaciones = 0
    for cat, esperado in CUOTAS_ESPERADAS_CATEGORIA.items():
        actual = conteo_categorias.get(cat, 0)
        estado = "OK" if actual == esperado else f"DESVIACIÓN (esperado {esperado})"
        if actual != esperado:
            desviaciones += 1
        print(f"      - {cat:<36}: {actual:4d} [{estado}]")

    categorias_extra = set(conteo_categorias.keys()) - set(CUOTAS_ESPERADAS_CATEGORIA.keys())
    if categorias_extra:
        print(f"      - Categorías no reconocidas: {categorias_extra}")

    print(f"    • Por dificultad Spider: {dict(conteo_dificultad)}")

    # 4. Validación cruzada contra los resultados reales de ejecución en SQLite
    incoherencias_validas = []
    incoherencias_sin_sem = []
    incoherencias_conceptuales = []
    conceptuales_mismo_output = []

    for reg in registros:
        cat = reg["categoria_error"]
        estado_eval = reg["resultado_consulta_evaluada"].get("estado")

        # Una consulta válida debe correr sin errores y tener etiqueta NONE
        if reg["es_valida"]:
            if cat != "NONE" or estado_eval != "EXITO":
                incoherencias_validas.append((reg["id"], cat, estado_eval))
        # Si tiene error sintáctico o semántico, SQLite sí o sí debió lanzar excepción
        elif "SINTACTICO" in cat or "SEMANTICO" in cat:
            if estado_eval == "EXITO":
                incoherencias_sin_sem.append((reg["id"], cat, estado_eval))
        # Por definición de Taipalus, un error conceptual puro SÍ ejecuta en el motor,
        # pero devuelve datos distintos a la consulta esperada
        elif cat == "CONCEPTUAL":
            if estado_eval != "EXITO":
                incoherencias_conceptuales.append(
                    (reg["id"], estado_eval, reg["resultado_consulta_evaluada"].get("mensaje"))
                )
            else:
                res_ok = reg["resultado_consulta_correcta"]
                res_ev = reg["resultado_consulta_evaluada"]
                # Ojo: si ambas devuelven exactamente lo mismo, puede ser un falso positivo
                # o simplemente que la tabla de prueba en Spider tenía muy pocas filas
                if (
                    res_ok.get("columnas") == res_ev.get("columnas")
                    and res_ok.get("filas") == res_ev.get("filas")
                    and res_ok.get("total_filas_obtenidas") == res_ev.get("total_filas_obtenidas")
                ):
                    conceptuales_mismo_output.append(reg["id"])

    print("\n[4] COHERENCIA ENTRE ETIQUETA Y EJECUCIÓN HÍBRIDA")
    print(f"    • Válidas con estado != EXITO               : {len(incoherencias_validas)}")
    print(f"    • Sintáctico/Semántico con estado == EXITO  : {len(incoherencias_sin_sem)}")
    print(f"    • Conceptual puro con error de ejecución    : {len(incoherencias_conceptuales)}")
    print(f"    • Conceptual puro con idéntico resultado BD : {len(conceptuales_mismo_output)} (casos con tablas vacías/pequeñas)")

    # 5. Veredicto final: solo pasa si todas las métricas de control están en cero
    todo_ok = (
        len(registros) == 1000
        and not errores_json
        and not campos_faltantes
        and ids_vistos == ids_esperados
        and len(semillas_incompletas) == 0
        and len(semillas_sin_control) == 0
        and len(textos_vacios) == 0
        and len(duplicados_sql_en_error) == 0
        and desviaciones == 0
        and not categorias_extra
        and len(incoherencias_validas) == 0
        and len(incoherencias_sin_sem) == 0
        and len(incoherencias_conceptuales) == 0
    )

    print("\n" + "=" * 72)
    if todo_ok:
        print("VEREDICTO FINAL: DATASET ÍNTEGRO Y LISTO PARA ENTRENAMIENTO/EVALUACIÓN")
    else:
        print("VEREDICTO FINAL: SE DETECTARON OBSERVACIONES (revisar secciones arriba)")
    print("=" * 72)

    return todo_ok


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audita la integridad del dataset sintético Titin-LLM.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_FILE,
        help="Ruta al archivo JSONL del dataset procesado.",
    )
    parser.add_argument(
        "--seeds",
        type=Path,
        default=DEFAULT_INPUT_SEEDS,
        help="Ruta al archivo JSONL de semillas correctas.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    auditar_dataset(dataset_file=args.dataset, input_seeds=args.seeds)