# Titin-LLM: Modelo de Lenguaje Especializado para Diagnóstico de Errores en Consultas SQL

Repositorio oficial con el código fuente, corpus curado y resultados experimentales de **Titin**, un modelo de lenguaje abierto especializado mediante ajuste fino (**QLoRA**) para detectar y clasificar errores en consultas SQL bajo la taxonomía de Taipalus et al. (2018), diseñado para operar íntegramente en inferencia local.

> **Trabajo de Titulación (Pregrado)**  
> **Título:** *Titin: Modelo de Lenguaje especializado para la detección y diagnóstico de errores en consultas SQL*  
> **Autor:** Víctor Manuel Cornejo Cáceres  
> **Profesor Guía:** Dr. Renzo Angles  
> **Institución:** Escuela de Ingeniería Civil en Computación, Facultad de Ingeniería — Universidad de Talca (Curicó, Chile), Noviembre 2026.

---

## Motivación y alcance

Los motores de bases de datos relacionales (RDBMS) tradicionales verifican con precisión la sintaxis y el catálogo físico, pero no advierten errores conceptuales donde una consulta compila y ejecuta sin fallos técnicos pero no responde al enunciado del problema. Por otra parte, delegar esta auditoría a modelos propietarios en la nube implica costos por *token*, latencia variable y exposición de esquemas relacionales (DDL) a infraestructura externa.

**Titin** especializa el modelo abierto `Qwen2.5-Coder-14B-Instruct` combinando **QLoRA** (4 bits `NF4`) con inyección directa del esquema DDL en el contexto (*In-Context Schema Grounding*). A partir de un esquema DDL, un enunciado en lenguaje natural y una consulta SQL, el modelo retorna un diagnóstico estructurado en JSON identificando cero, una o múltiples categorías de error coexistentes:

* **`SINTACTICO`:** Infracción gramatical o léxica del estándar ANSI-SQL que impide el parseo.
* **`SEMANTICO`:** Sintaxis válida, pero viola el esquema DDL, el tipado estricto o reglas ANSI-SQL (por ejemplo, `ONLY_FULL_GROUP_BY` o agregaciones en `WHERE`).
* **`CONCEPTUAL`:** Sintaxis y semántica válidas en SQL estándar, pero la lógica relacional no resuelve la intención del enunciado.

### Formato de salida

```json
{
  "tiene_error": true,
  "errores_detectados": ["SEMANTICO", "CONCEPTUAL"]
}
```

---

## Resultados experimentales ($N = 148$, esquemas inéditos)

Todas las evaluaciones se ejecutaron en **Ollama** en modo *Zero-Shot*, con decodificación determinista (`temperature = 0.0`, `random_seed = 0`, `num_ctx = 4096`) sobre la partición de prueba (`data/processed/dataset_test.jsonl`), construida bajo disyunción estricta por base de datos (*Cross-Database Split*). Los resultados completos y resumidos de los diez modelos base y ambas iteraciones de Titin se encuentran versionados en `outputs/models/benchmarks/`.

| Modelo | Exp. A: Alucinación ($\downarrow$) | Exp. B: Acc / F1 Binario ($\uparrow$) | Exp. C: Acc / F1-Macro ($\uparrow$) | Exp. D: Exact Match / F1-Micro ($\uparrow$) | Latencia Prom. ($\downarrow$) | JSON OK |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `qwen2.5-coder:14b` (Base) | 2,70% | 0,8919 / 0,8857 | 0,6136 / 0,6724 | 0,4328 / 0,8683 | **1,07 s** | 100,0% |
| **`Titin v1.0` (QLoRA)** | **0,00%** | 0,9595 / 0,9589 | 0,9091 / 0,9071 | 0,5224 / 0,8754 | 1,87 s | **100,0%** |
| **`Titin v1.1` (QLoRA)** | 5,41% | **0,9730 / 0,9737** | **0,9091 / 0,9165** | **0,6567 / 0,8963** | 2,05 s | **100,0%** |

Ambas iteraciones cuantizadas a `GGUF Q4_K_M` ($\sim 9{,}0\text{ GB}$ de VRAM) conforman una **frontera operativa de Pareto** para distintos escenarios docentes:

* **`Titin v1.0` (Perfil conservador):** Entrenado sobre la distribución original del corpus ($1{,}0\times$) con $r = 16, \alpha = 32$. Erradica las alucinaciones sobre consultas válidas (`0,00%`, 37/37 verdaderos negativos) y alcanza un 97,62% de precisión micro en errores compuestos. Recomendado para evaluación automática donde una falsa alarma perjudica al estudiante.
* **`Titin v1.1` (Perfil exhaustivo):** Incorpora balanceo estratificado dirigido sobre entrenamiento (manteniendo `val` intacto en $1{,}0\times$), orden canónico de etiquetas JSON y rango LoRA ampliado ($r = 32, \alpha = 64$). Maximiza la cobertura en detección binaria (`97,30%`, cero falsos negativos), clasificación multiclase (`F1-Macro = 0,9165`) y errores múltiples coexistentes (`Exact Match = 65,67%`, elevando el *Recall* conceptual compuesto de 58,49% a 73,58%).

---

## Estructura del repositorio

```text
Titin-LLM/
├── .gitignore
├── data/
│   ├── interim/
│   │   └── dataset_250_correctas.jsonl           # 250 consultas semilla verificadas (50 BDs de Spider)
│   └── processed/
│       ├── dataset_1000_titin.jsonl              # Corpus completo curado (1.000 instancias)
│       ├── dataset_train.jsonl                   # Partición de entrenamiento (70%, disjunta por BD)
│       ├── dataset_val.jsonl                     # Partición de validación (15%, disjunta por BD)
│       └── dataset_test.jsonl                    # Partición de prueba reservada (148 instancias)
├── outputs/
│   └── models/
│       └── benchmarks/
│           ├── Baseline/
│           │   ├── resultados_benchmark_llms.json
│           │   └── resumen_metricas_llms.json    # Benchmark Zero-Shot de 10 modelos base
│           ├── Titin_v1.0/
│           │   ├── resultados_Titin_V1.0_benchmark_llms.json
│           │   └── Titin_V1.0_resumen_metricas_llms.json
│           └── Titin_v1.1/
│               ├── resultados_Titin_V1.1_benchmark_llms.json
│               └── Titin_V1.1_resumen_metricas_llms.json
└── src/
    └── titin_llm/
        ├── data/
        │   ├── build_correct.py                  # Muestreo estratificado de las 250 semillas de Spider
        │   ├── clean_unused_dbs.py               # Depuración de bases de datos SQLite no seleccionadas
        │   ├── self_instruct.py                  # Generación sintética y validación híbrida (SQLGlot + SQLite)
        │   ├── audit.py                          # Auditoría automática de cuotas e integridad del JSONL
        │   └── split_dataset.py                  # Partición estratificada Cross-Database Split (70/15/15)
        ├── training/
        │   ├── entrenar_peft_qwen25_coder_Titin_V1.0.py  # Ajuste fino QLoRA v1.0 + fusión BF16
        │   └── entrenar_peft_qwen25_coder_Titin_V1.1.py  # Ajuste fino QLoRA v1.1 + fusión BF16
        ├── evaluation/
        │   ├── evaluar_llms_benchmark.py         # Orquestador de los 4 experimentos (Exp. A, B, C y D)
        │   └── resumen.py                        # Cálculo y consolidación de métricas en JSON
        └── utils/
            └── visualizer.py                     # Inspector gráfico en Tkinter para revisión manual de instancias
```

> **Nota sobre archivos excluidos:** Las bases de datos crudas del benchmark Spider (`spider_data/`, archivos `.sqlite`) y los pesos/artefactos pesados del modelo (`safetensors`, `.gguf`) están excluidos mediante `.gitignore` para mantener el repositorio liviano.

---

## Entorno de hardware e instalación

### Servidor de pruebas utilizado
* **CPU:** AMD Ryzen Threadripper 9970X (32 núcleos / 64 hilos)
* **RAM:** 128 GB
* **GPU:** NVIDIA GeForce RTX 5090 (GB202, 32 GB VRAM, CUDA 12.8)
* **Motor de inferencia local:** Ollama

### Instalación de dependencias

```bash
git clone https://github.com/VCornejo10/Titin-LLM.git
cd Titin-LLM

python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
```

Instala PyTorch con soporte CUDA (ajusta `cu128` según la versión de CUDA de tu servidor) y las librerías requeridas por los módulos de datos, entrenamiento y evaluación:

```bash
# PyTorch (CUDA 12.8 para NVIDIA RTX 5090 / arquitectura Blackwell)
pip install torch --index-url https://download.pytorch.org/whl/cu128

# Entrenamiento supervisado QLoRA (Hugging Face)
pip install transformers datasets peft trl accelerate bitsandbytes safetensors

# Curación de datos, evaluación sobre Ollama y conversión GGUF
pip install sqlglot openai gguf sentencepiece protobuf
```

---

## Guía de reproducción

### 1. Reconstrucción opcional del dataset (Spider)
Las particiones listas para entrenar y evaluar ya están incluidas en `data/processed/`. Si deseas regenerar el corpus desde cero:

1. Descarga el benchmark oficial [Spider (Yale)](https://yale-lily.github.io/spider) y coloca `spider_data/` dentro de `data/raw/`.
2. Ejecuta los scripts del pipeline en orden:

```bash
python src/titin_llm/data/build_correct.py
python src/titin_llm/data/clean_unused_dbs.py
python src/titin_llm/data/self_instruct.py
python src/titin_llm/data/audit.py
python src/titin_llm/data/split_dataset.py
```

Para inspeccionar visualmente las instancias generadas, las etiquetas taxonómicas y las salidas de SQLite/SQLGlot:

```bash
python src/titin_llm/utils/visualizer.py
```

### 2. Entrenamiento QLoRA (`Titin v1.0` y `Titin v1.1`)
Ambos scripts verifican explícitamente que no exista solapamiento de esquemas entre `train` y `val`, calculan la pérdida únicamente sobre el JSON del asistente (`assistant_only_loss=True`), guardan el historial `training_history_*.json` y fusionan los adaptadores en `BF16`:

```bash
# Iteración 1: Titin v1.0 (r=16, alpha=32, lr=2e-4, 3 épocas, distribución 1.0x)
python src/titin_llm/training/entrenar_peft_qwen25_coder_Titin_V1.0.py \
  --train-file data/processed/dataset_train.jsonl \
  --val-file data/processed/dataset_val.jsonl

# Iteración 2: Titin v1.1 (r=32, alpha=64, lr=1.5e-4, 4 épocas, balanceo dirigido + orden canónico)
python src/titin_llm/training/entrenar_peft_qwen25_coder_Titin_V1.1.py \
  --train-file data/processed/dataset_train.jsonl \
  --val-file data/processed/dataset_val.jsonl
```

### 3. Conversión a GGUF (`Q4_K_M`) y despliegue en Ollama
Para empaquetar cualquiera de las versiones fusionadas en 4 bits ($\sim 9{,}0\text{ GB}$) manteniendo el formato ChatML oficial de `qwen2.5-coder:14b`:

```bash
# 1. Convertir los pesos fusionados BF16 a GGUF mediante llama.cpp
python llama.cpp/convert_hf_to_gguf.py \
  ./qwen25_coder_14b_Titin_v1.1_merged \
  --outfile titin_v1.1_bf16.gguf \
  --outtype bf16

# 2. Cuantizar a Q4_K_M
llama-quantize titin_v1.1_bf16.gguf titin_v1.1_Q4_K_M.gguf Q4_K_M

# 3. Exportar la plantilla oficial del modelo base y ajustar la ruta FROM
ollama show qwen2.5-coder:14b --modelfile > Modelfile.titin
# Reemplazar FROM por la ruta absoluta a titin_v1.1_Q4_K_M.gguf y agregar: PARAMETER num_ctx 4096

# 4. Registrar el modelo en Ollama
ollama create qwen25-coder-14b-titin:v1.1 -f Modelfile.titin
```

### 4. Evaluación y consolidación de métricas
Con Ollama activo y el modelo registrado, ejecuta el benchmark sobre `data/processed/dataset_test.jsonl` y genera el resumen de métricas:

```bash
python src/titin_llm/evaluation/evaluar_llms_benchmark.py
python src/titin_llm/evaluation/resumen.py
```

---

## Referencias principales

* Taipalus, T., Siponen, M., & Vartiainen, T. (2018). *Errors and complications in SQL query formulation*. ACM Transactions on Computing Education (TOCE), 18(3), 1–29.
* Yu, T., et al. (2018). *Spider: A Large-Scale Human-Labeled Dataset for Complex and Cross-Domain Semantic Parsing and Text-to-SQL Task*. EMNLP.
* Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. (2023). *QLoRA: Efficient Finetuning of Quantized LLMs*. NeurIPS.
* Zhou, C., et al. (2023). *LIMA: Less Is More for Alignment*. NeurIPS.
* Hui, B., et al. (2024). *Qwen2.5-Coder Technical Report*. arXiv:2409.12186.

---

