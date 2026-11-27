"""
Entrenamiento PEFT (QLoRA 4-bit) de Qwen/Qwen2.5-Coder-14B-Instruct -> Titin v1.0
Entrenamiento supervisado (SFT) utilizando particiones disjuntas por base de datos:
  - dataset_train.jsonl (entrenamiento)
  - dataset_val.jsonl   (validación cross-database para eval_loss y mejor checkpoint)

Incluye:
  - Verificación estricta de cero fuga de esquemas entre train y val.
  - Desacoplamiento de instrucciones de tarea sin alterar la distribución original (1.0x).
  - Enmascaramiento de pérdida (loss solo sobre la respuesta JSON del asistente).
  - Registro del historial de entrenamiento (train_loss / eval_loss) en JSON.
  - Fusión final opcional de adaptadores LoRA en bf16 para importar a Ollama.
"""

import argparse
import json
import math
import os
import random
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from trl import SFTConfig, SFTTrainer

# =========================================================================
# 1. CONFIGURACIÓN GENERAL Y DE HIPERPARÁMETROS PEFT
# =========================================================================
RANDOM_SEED = 0
random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_TRAIN_FILE = BASE_DIR / "dataset_train.jsonl"
DEFAULT_VAL_FILE = BASE_DIR / "dataset_val.jsonl"
DEFAULT_OUTPUT_ADAPTER_DIR = BASE_DIR / "qwen25_coder_14b_Titin_v1.0"
DEFAULT_OUTPUT_MERGED_DIR = BASE_DIR / "qwen25_coder_14b_Titin_v1.0_merged"

MODEL_ID = "Qwen/Qwen2.5-Coder-14B-Instruct"
MAX_SEQ_LENGTH = 4096
CLASES_ERROR = ["SINTACTICO", "SEMANTICO", "CONCEPTUAL"]

# Hiperparámetros QLoRA para GPU RTX 5090 (32 GB VRAM)
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
NUM_EPOCHS = 3
BATCH_SIZE = 2
GRAD_ACCUM_STEPS = 8      # Batch efectivo = 16
LEARNING_RATE = 2e-4
FUSIONAR_PARA_OLLAMA = True

INSTRUCCION_VALIDACION = (
    "Evalúa si la consulta SQL tiene algún error (sintáctico, semántico contra el DDL o conceptual respecto al enunciado). "
    "Si la consulta es correcta, responde tiene_error=false y errores_detectados=[]."
)

INSTRUCCION_DIAGNOSTICO = (
    "Determina si la consulta SQL es completamente correcta (tiene_error=false) o si contiene algún error "
    "sintáctico, semántico o conceptual (tiene_error=true), e identifica su categoría."
)

INSTRUCCION_EXHAUSTIVA = (
    "Analiza toda la consulta de forma exhaustiva para detectar TODAS las categorías de error presentes "
    "('SINTACTICO', 'SEMANTICO' y/o 'CONCEPTUAL'), incluso si coexisten múltiples fallos."
)


# =========================================================================
# 2. CARGA, VERIFICACIÓN CROSS-DATABASE Y FORMATEO DE PROMPTS
# =========================================================================
def cargar_jsonl(ruta: Path) -> list[dict]:
    if not ruta.exists():
        raise FileNotFoundError(f"No se encontró el archivo JSONL: {ruta}")
    with ruta.open("r", encoding="utf-8") as f:
        return [json.loads(linea) for linea in f if linea.strip()]


def extraer_etiquetas_reales(reg: dict) -> list[str]:
    if reg.get("es_valida") or reg.get("categoria_error") == "NONE":
        return []
    return [
        c.strip()
        for c in str(reg.get("categoria_error", "")).split("+")
        if c.strip() in CLASES_ERROR
    ]


def seleccionar_instruccion(etiquetas: list[str], rng: random.Random) -> str:
    """
    Asigna instrucciones de forma balanceada para evitar que el modelo
    asocie una redacción particular con la obligación de reportar error.
    """
    if len(etiquetas) == 0:
        return rng.choice([INSTRUCCION_VALIDACION, INSTRUCCION_DIAGNOSTICO])
    if len(etiquetas) == 1:
        return INSTRUCCION_EXHAUSTIVA if rng.random() < 0.25 else INSTRUCCION_DIAGNOSTICO
    return INSTRUCCION_DIAGNOSTICO if rng.random() < 0.20 else INSTRUCCION_EXHAUSTIVA


def construir_prompt_usuario(reg: dict, instruccion: str) -> str:
    return f"""Eres un auditor experto en bases de datos relacionales y estándar ANSI-SQL.

### DEFINICIONES TAXONÓMICAS:
- SINTACTICO: Error gramatical que impide el parseo ANSI-SQL (palabras clave mal escritas, comas/paréntesis erróneos, orden de cláusulas ilegal, HAVING sin GROUP BY).
- SEMANTICO: Sintaxis válida, pero viola el esquema DDL o reglas semánticas ANSI-SQL (tabla/columna inexistente, violación de ONLY_FULL_GROUP_BY, agregación en WHERE, incompatibilidad de tipos).
- CONCEPTUAL: Sintaxis y semántica válidas en SQL estándar, pero la lógica relacional no resuelve la intención del enunciado (JOIN incorrecto, filtros/operadores erróneos, agrupación o agregación equivocada, ordenamiento invertido).

### CONTEXTO DEL ESQUEMA (DDL):
{reg['esquema_ddl']}

### ENUNCIADO DEL PROBLEMA:
"{reg['enunciado']}"

### CONSULTA SQL A AUDITAR:
{reg['consulta_evaluada']}

### INSTRUCCIÓN:
{instruccion}

Responde ÚNICAMENTE un objeto JSON válido, directo y conciso con esta estructura exacta:
{{
  "tiene_error": true o false,
  "errores_detectados": ["lista con cero o más elementos de: SINTACTICO, SEMANTICO, CONCEPTUAL"]
}}"""


def preparar_datasets(train_path: Path, val_path: Path) -> tuple[Dataset, Dataset]:
    train_raw = cargar_jsonl(train_path)
    val_raw = cargar_jsonl(val_path)

    # Control estricto de cero fuga de esquemas entre entrenamiento y validación
    dbs_train = {r["base_de_datos"] for r in train_raw}
    dbs_val = {r["base_de_datos"] for r in val_raw}
    solapadas = dbs_train & dbs_val
    assert not solapadas, (
        f"Error crítico: se detectó fuga de esquemas entre train y val ({solapadas})."
    )
    print(
        f"Verificación Cross-Database OK: {len(dbs_train)} BDs en train "
        f"| {len(dbs_val)} BDs en val (0 solapamientos)."
    )

    rng_train = random.Random(RANDOM_SEED)
    rng_val = random.Random(RANDOM_SEED + 1)
    rng_train.shuffle(train_raw)

    def a_formato_mensajes(lista: list[dict], rng: random.Random) -> Dataset:
        filas = []
        for reg in lista:
            etiquetas = extraer_etiquetas_reales(reg)
            instruccion = seleccionar_instruccion(etiquetas, rng)
            respuesta_json = json.dumps(
                {
                    "tiene_error": len(etiquetas) > 0,
                    "errores_detectados": etiquetas,
                },
                ensure_ascii=False,
            )
            filas.append(
                {
                    "messages": [
                        {"role": "user", "content": construir_prompt_usuario(reg, instruccion)},
                        {"role": "assistant", "content": respuesta_json},
                    ]
                }
            )
        return Dataset.from_list(filas)

    return a_formato_mensajes(train_raw, rng_train), a_formato_mensajes(val_raw, rng_val)


# =========================================================================
# 3. ENTRENAMIENTO QLORA Y FUSIÓN DE ADAPTADORES
# =========================================================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Entrena Titin v1.0 con QLoRA usando train y val disjuntos.")
    parser.add_argument("--train-file", type=Path, default=DEFAULT_TRAIN_FILE)
    parser.add_argument("--val-file", type=Path, default=DEFAULT_VAL_FILE)
    parser.add_argument("--adapter-dir", type=Path, default=DEFAULT_OUTPUT_ADAPTER_DIR)
    parser.add_argument("--merged-dir", type=Path, default=DEFAULT_OUTPUT_MERGED_DIR)
    parser.add_argument("--no-merge", action="store_true", help="Omitir fusión final en bf16.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    print(f"Cargando entrenamiento desde : {args.train_file}")
    print(f"Cargando validación desde    : {args.val_file}")
    train_ds, val_ds = preparar_datasets(args.train_file, args.val_file)
    print(f"Instancias entrenamiento: {len(train_ds)} | Validación: {len(val_ds)}")

    # Cálculo exacto de pasos de warmup (10% del total)
    batch_efectivo = BATCH_SIZE * GRAD_ACCUM_STEPS
    pasos_por_epoca = math.ceil(len(train_ds) / batch_efectivo)
    pasos_totales = pasos_por_epoca * NUM_EPOCHS
    warmup_steps = max(1, int(pasos_totales * 0.10))
    print(f"Planificación: {pasos_por_epoca} pasos/época | {pasos_totales} pasos totales | warmup={warmup_steps}")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    print(f"\nCargando modelo base: {MODEL_ID}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto",
        dtype=torch.bfloat16,
    )
    model = prepare_model_for_kbit_training(model)

    peft_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    )

    sft_config = SFTConfig(
        output_dir=str(args.adapter_dir),
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM_STEPS,
        learning_rate=LEARNING_RATE,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        weight_decay=0.01,
        bf16=True,
        logging_steps=5,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        max_length=MAX_SEQ_LENGTH,
        assistant_only_loss=True,
        report_to="none",
        seed=RANDOM_SEED,
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        peft_config=peft_config,
    )

    print("\nIniciando entrenamiento QLoRA (Titin v1.0)...")
    trainer.train()

    print(f"\nGuardando adaptadores LoRA en: {args.adapter_dir}")
    args.adapter_dir.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(str(args.adapter_dir))
    tokenizer.save_pretrained(str(args.adapter_dir))

    # Guardar métricas de pérdida (train_loss y eval_loss) para documentar convergencia
    history_path = args.adapter_dir / "training_history_v1.0.json"
    with history_path.open("w", encoding="utf-8") as f_hist:
        json.dump(
            {
                "best_model_checkpoint": trainer.state.best_model_checkpoint,
                "best_eval_loss": trainer.state.best_metric,
                "log_history": trainer.state.log_history,
            },
            f_hist,
            indent=2,
            ensure_ascii=False,
        )
    print(f"Historial de entrenamiento guardado en: {history_path}")

    if FUSIONAR_PARA_OLLAMA and not args.no_merge:
        print("\nLiberando modelo cuantizado y fusionando adaptadores LoRA en bf16...")
        del trainer, model
        torch.cuda.empty_cache()

        base_model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            dtype=torch.bfloat16,
            device_map="cpu",
        )
        merged_model = PeftModel.from_pretrained(base_model, str(args.adapter_dir))
        merged_model = merged_model.merge_and_unload()

        args.merged_dir.mkdir(parents=True, exist_ok=True)
        merged_model.save_pretrained(str(args.merged_dir), safe_serialization=True)
        tokenizer.save_pretrained(str(args.merged_dir))
        print(f"Modelo fusionado guardado en: {args.merged_dir}")


if __name__ == "__main__":
    main()