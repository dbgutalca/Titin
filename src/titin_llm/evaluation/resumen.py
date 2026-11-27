"""
Extrae un resumen compacto de métricas desde 'resultados_benchmark_llms.json',
eliminando las trazas instancia por instancia ('predicciones') y conservando
únicamente las estadísticas relevantes por modelo y experimento.
"""

import os
import json

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_JSON = os.path.join(BASE_DIR, "resultados_Titin_V1.0_benchmark_llms.json")
OUTPUT_JSON = os.path.join(BASE_DIR, "Titin_V1.0_resumen_metricas_llms.json")


def generar_resumen_metricas(ruta_entrada: str, ruta_salida: str) -> None:
    if not os.path.exists(ruta_entrada):
        raise FileNotFoundError(f"No se encontró el archivo de entrada: {ruta_entrada}")

    with open(ruta_entrada, "r", encoding="utf-8") as f:
        data = json.load(f)

    resumen = {
        "metadata": data.get("metadata", {}),
        "resultados_por_modelo": {}
    }

    for modelo, experimentos in data.get("resultados_por_modelo", {}).items():
        resumen_modelo = {}

        for nombre_exp, contenido in experimentos.items():
            metricas = dict(contenido.get("metricas", {}))
            predicciones = contenido.get("predicciones", [])

            # Agregar control de calidad de parseo JSON sin guardar los logs individuales
            total = len(predicciones)
            parse_ok = sum(1 for p in predicciones if p.get("pred", {}).get("parse_ok", False))
            metricas["instancias_parseadas_ok"] = parse_ok
            metricas["tasa_parseo_ok"] = round(parse_ok / total, 4) if total > 0 else 0.0

            resumen_modelo[nombre_exp] = metricas

        resumen["resultados_por_modelo"][modelo] = resumen_modelo

    with open(ruta_salida, "w", encoding="utf-8") as f_out:
        json.dump(resumen, f_out, ensure_ascii=False, indent=2)

    peso_orig_kb = os.path.getsize(ruta_entrada) / 1024
    peso_nuevo_kb = os.path.getsize(ruta_salida) / 1024
    print(f"Resumen generado exitosamente en: {ruta_salida}")
    print(f"Modelos procesados: {len(resumen['resultados_por_modelo'])}")
    print(f"Tamaño reducido: {peso_orig_kb:.1f} KB -> {peso_nuevo_kb:.1f} KB")


if __name__ == "__main__":
    generar_resumen_metricas(INPUT_JSON, OUTPUT_JSON)