"""
Inspector visual (GUI en Tkinter) para auditar manualmente las semillas y diagnósticos.

Más allá de las métricas automáticas de audit.py, este visor sirve para hacer
inspección cualitativa caso por caso antes de entrenar el modelo: permite navegar
al azar por cada semilla de Spider y comparar lado a lado la consulta correcta,
las 3 variantes erróneas generadas por el LLM, sus salidas reales en SQLite y
la explicación pedagógica asociada.
"""

import argparse
import json
import random
import re
import tkinter as tk
from collections import defaultdict
from pathlib import Path
from tkinter import messagebox, scrolledtext, ttk

# Subimos 3 niveles desde src/titin_llm/utils/visualizer.py hasta la raíz (Titin-LLM/)
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ARCHIVO_JSONL = PROJECT_ROOT / "data" / "processed" / "dataset_1000_titin.jsonl"


def extraer_errores(item: dict) -> list[str]:
    """Separa la etiqueta 'categoria_error' en una lista limpia (ej. ['SINTACTICO', 'SEMANTICO'])."""
    cat = str(item.get("categoria_error", "NONE")).strip().upper()
    if cat in ("NONE", "NINGUNO", "CORRECTA", "SIN ERROR", ""):
        return []
    return [c.strip() for c in cat.split("+") if c.strip()]


def formatear_resultado_motor(res: dict | str | None) -> str:
    """Convierte el JSON de ejecución en SQLite en una tabla legible para mostrar en pantalla."""
    if not res:
        return "Sin información de ejecución registrada."
    if isinstance(res, str):
        return res

    estado = res.get("estado", "DESCONOCIDO")
    if estado != "EXITO":
        mensaje = res.get("mensaje") or res.get("error") or "Error sin detalle."
        return f"[{estado}]\n{mensaje}"

    columnas = res.get("columnas", [])
    filas = res.get("filas", [])
    total = res.get("total_filas_obtenidas", len(filas))

    salida = [f"[EXITO] Total de filas obtenidas: {total}"]
    if columnas:
        salida.append("Columnas: " + " | ".join(str(c) for c in columnas))
        salida.append("-" * 60)
    if filas:
        for fila in filas:
            salida.append(" | ".join(str(val) for val in fila))
        if total > len(filas):
            salida.append(f"... ({total - len(filas)} filas adicionales omitidas)")
    else:
        salida.append("(0 filas devueltas)")

    return "\n".join(salida)


def analizar_estructura_ddl(ddl: str) -> str:
    """
    Extrae un resumen rápido de tablas, llaves primarias (PK) y foráneas (FK)
    para no tener que leer el DDL crudo a mano al revisar un error semántico o conceptual.
    """
    if not ddl or not ddl.strip():
        return "No hay esquema DDL disponible en este registro."

    bloques_create = re.findall(
        r"CREATE\s+TABLE\s+[`\"\[\]]?(\w+)[`\"\[\]]?\s*\((.*?)\);",
        ddl,
        flags=re.IGNORECASE | re.DOTALL,
    )

    if not bloques_create:
        return f"=== ESQUEMA DDL COMPLETO ===\n\n{ddl}"

    resumen = [f"=== RESUMEN RELACIONAL ({len(bloques_create)} TABLAS) ===\n"]
    relaciones_globales = []

    for nombre_tabla, cuerpo in bloques_create:
        lineas = [line.strip().rstrip(",") for line in cuerpo.splitlines() if line.strip()]
        columnas = []
        pks = []
        fks = []

        for linea in lineas:
            upper_l = linea.upper()
            if upper_l.startswith("PRIMARY KEY"):
                pks.append(linea)
            elif upper_l.startswith("FOREIGN KEY"):
                fks.append(linea)
                relaciones_globales.append(f"  • {nombre_tabla}: {linea}")
            elif upper_l.startswith(("CONSTRAINT", "UNIQUE", "CHECK")):
                continue
            else:
                columnas.append(f"    - {linea}")
                if "PRIMARY KEY" in upper_l:
                    pks.append(linea.split()[0])
                if "REFERENCES" in upper_l:
                    fks.append(linea)
                    relaciones_globales.append(f"  • {nombre_tabla}: {linea}")

        resumen.append(f"📌 Tabla: {nombre_tabla}")
        if pks:
            resumen.append(f"   🔑 PK: {', '.join(pks)}")
        if fks:
            resumen.append(f"   🔗 FK: {' | '.join(fks)}")
        resumen.append("   📋 Columnas:")
        resumen.extend(columnas)
        resumen.append("")

    if relaciones_globales:
        resumen.append("=== MAPA DE RELACIONES (FOREIGN KEYS) ===")
        resumen.extend(relaciones_globales)
        resumen.append("")

    resumen.append("=== SENTENCIAS DDL ORIGINALES ===")
    resumen.append(ddl.strip())
    return "\n".join(resumen)


def agrupar_por_semilla(ruta: Path) -> list[tuple[str, list[dict]]]:
    """
    Agrupa los registros del JSONL por su 'seed_id' y los ordena dejando
    primero la consulta correcta (0 errores) y luego las variantes de 1, 2 y 3 errores.
    """
    grupos = defaultdict(list)

    with ruta.open("r", encoding="utf-8") as f:
        for linea in f:
            linea = linea.strip()
            if not linea:
                continue
            try:
                item = json.loads(linea)
            except json.JSONDecodeError:
                continue

            semilla_id = item.get("seed_id")
            db_id = item.get("base_de_datos", "sin_db")
            enunciado = item.get("enunciado", "").strip()

            clave = (
                f"Seed #{semilla_id} [{db_id}]"
                if semilla_id is not None
                else f"[{db_id}] {enunciado}"
            )
            grupos[clave].append(item)

    resultado = []
    for clave, items in grupos.items():
        items_ordenados = sorted(
            items,
            key=lambda x: (not x.get("es_valida", False), len(extraer_errores(x)), x.get("id", 0)),
        )
        resultado.append((clave, items_ordenados))
    return resultado


class VisorRandomApp:
    """Interfaz gráfica en tema oscuro para revisar cada semilla y sus variantes."""

    def __init__(self, root: tk.Tk, grupos: list[tuple[str, list[dict]]]):
        self.root = root
        self.grupos = grupos

        self.root.title("Titin-LLM | Inspector de Semillas y Diagnóstico SQL")
        self.root.geometry("1240x840")
        self.root.configure(bg="#1e1e2e")

        self._configurar_estilos()
        self._construir_interfaz()
        self.mostrar_aleatorio()

    def _configurar_estilos(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TNotebook", background="#1e1e2e", borderwidth=0)
        style.configure(
            "TNotebook.Tab",
            background="#313244",
            foreground="#cdd6f4",
            padding=[14, 7],
            font=("Segoe UI", 10, "bold"),
        )
        style.map(
            "TNotebook.Tab",
            background=[("selected", "#89b4fa")],
            foreground=[("selected", "#11111b")],
        )

    def _construir_interfaz(self):
        # Barra superior de navegación (también responde a la barra espaciadora)
        nav_frame = tk.Frame(self.root, bg="#181825", padx=14, pady=10)
        nav_frame.pack(fill=tk.X)

        tk.Button(
            nav_frame,
            text="🎲 Otra semilla al azar (Espacio)",
            command=self.mostrar_aleatorio,
            bg="#89b4fa",
            fg="#11111b",
            relief=tk.FLAT,
            padx=14,
            pady=5,
            font=("Segoe UI", 10, "bold"),
            cursor="hand2",
        ).pack(side=tk.LEFT)

        self.lbl_info_idx = tk.Label(
            nav_frame,
            text="",
            bg="#181825",
            fg="#a6e3a1",
            font=("Segoe UI", 11, "bold"),
            padx=15,
        )
        self.lbl_info_idx.pack(side=tk.LEFT)

        # Cabecera con la base de datos, dificultad Spider y enunciado en lenguaje natural
        context_frame = tk.Frame(self.root, bg="#1e1e2e", padx=14, pady=8)
        context_frame.pack(fill=tk.X)

        self.lbl_db_diff = tk.Label(
            context_frame,
            text="",
            bg="#1e1e2e",
            fg="#f9e2af",
            font=("Segoe UI", 10, "bold"),
            anchor="w",
        )
        self.lbl_db_diff.pack(fill=tk.X)

        self.lbl_pregunta = tk.Label(
            context_frame,
            text="",
            bg="#1e1e2e",
            fg="#ffffff",
            font=("Segoe UI", 12, "bold"),
            wraplength=1180,
            justify=tk.LEFT,
            anchor="w",
            pady=4,
        )
        self.lbl_pregunta.pack(fill=tk.X)

        # Notebook con pestañas para la semilla correcta, cada error y el esquema DDL
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=14, pady=(4, 14))

        self.root.bind("<space>", lambda e: self.mostrar_aleatorio())

    def _crear_caja_texto(
        self,
        parent,
        contenido: str,
        height: int = 6,
        fg: str = "#cdd6f4",
        font: tuple = ("Consolas", 10),
        wrap=tk.NONE,
    ) -> scrolledtext.ScrolledText:
        txt = scrolledtext.ScrolledText(
            parent,
            height=height,
            bg="#11111b",
            fg=fg,
            font=font,
            wrap=wrap,
            relief=tk.FLAT,
            padx=10,
            pady=8,
        )
        txt.insert(tk.END, contenido)
        txt.config(state=tk.DISABLED)
        return txt

    def _construir_pestana_semilla(self, item: dict):
        """Pestaña 1: Consulta SQL correcta (Gold Standard) y su ejecución en SQLite."""
        tab_frame = tk.Frame(self.notebook, bg="#181825", padx=14, pady=12)
        self.notebook.add(tab_frame, text=f"✅ Semilla Correcta (ID {item.get('id', '-')})")

        sql_correcta = item.get("consulta_correcta") or item.get("consulta_evaluada", "")
        res_correcta = formatear_resultado_motor(
            item.get("resultado_consulta_correcta") or item.get("resultado_consulta_evaluada")
        )
        diag = item.get("diagnostico_detallado", "Consulta válida.")

        tk.Label(
            tab_frame,
            text="Consulta SQL Correcta (Canónica):",
            bg="#181825",
            fg="#a6e3a1",
            font=("Segoe UI", 10, "bold"),
            anchor="w",
        ).pack(fill=tk.X)

        txt_sql = self._crear_caja_texto(tab_frame, sql_correcta, height=7, fg="#a6e3a1", font=("Consolas", 11), wrap=tk.WORD)
        txt_sql.pack(fill=tk.X, pady=(4, 12))

        tk.Label(
            tab_frame,
            text="Resultado de Ejecución en SQLite:",
            bg="#181825",
            fg="#89dceb",
            font=("Segoe UI", 10, "bold"),
            anchor="w",
        ).pack(fill=tk.X)

        txt_res = self._crear_caja_texto(tab_frame, res_correcta, height=11, fg="#cdd6f4", font=("Consolas", 10))
        txt_res.pack(fill=tk.BOTH, expand=True, pady=(4, 12))

        tk.Label(
            tab_frame,
            text="Validación:",
            bg="#181825",
            fg="#f9e2af",
            font=("Segoe UI", 10, "bold"),
            anchor="w",
        ).pack(fill=tk.X)

        txt_diag = self._crear_caja_texto(tab_frame, diag, height=4, fg="#cdd6f4", font=("Segoe UI", 10), wrap=tk.WORD)
        txt_diag.pack(fill=tk.X, pady=(4, 0))

    def _construir_pestana_error(self, item: dict, errores: list[str], idx_fallback: int):
        """Pestañas 2 a 4: Comparación lado a lado entre la consulta errónea y la correcta."""
        titulo_tab = f"❌ {' + '.join(errores)} (ID {item.get('id', idx_fallback)})"
        tab_frame = tk.Frame(self.notebook, bg="#181825", padx=12, pady=10)
        self.notebook.add(tab_frame, text=titulo_tab)

        comparador = tk.Frame(tab_frame, bg="#181825")
        comparador.pack(fill=tk.BOTH, expand=True)
        comparador.columnconfigure(0, weight=1)
        comparador.columnconfigure(1, weight=1)
        comparador.rowconfigure(1, weight=1)
        comparador.rowconfigure(3, weight=2)

        # Columna izquierda: Consulta con error inyectado y lo que devolvió el motor/AST
        tk.Label(
            comparador,
            text="❌ Consulta SQL Incorrecta (Evaluada):",
            bg="#181825",
            fg="#f38ba8",
            font=("Segoe UI", 10, "bold"),
            anchor="w",
        ).grid(row=0, column=0, sticky="ew", padx=(0, 6))

        txt_sql_err = self._crear_caja_texto(
            comparador,
            item.get("consulta_evaluada", ""),
            height=6,
            fg="#f38ba8",
            font=("Consolas", 10),
            wrap=tk.WORD,
        )
        txt_sql_err.grid(row=1, column=0, sticky="nsew", padx=(0, 6), pady=(3, 8))

        tk.Label(
            comparador,
            text="⚠️ Resultado que arroja la Consulta Incorrecta:",
            bg="#181825",
            fg="#fab387",
            font=("Segoe UI", 10, "bold"),
            anchor="w",
        ).grid(row=2, column=0, sticky="ew", padx=(0, 6))

        txt_res_err = self._crear_caja_texto(
            comparador,
            formatear_resultado_motor(item.get("resultado_consulta_evaluada")),
            height=8,
            fg="#fab387",
            font=("Consolas", 9),
        )
        txt_res_err.grid(row=3, column=0, sticky="nsew", padx=(0, 6), pady=(3, 8))

        # Columna derecha: Consulta correcta de referencia y tabla esperada
        tk.Label(
            comparador,
            text="✅ Consulta SQL Correcta (Referencia):",
            bg="#181825",
            fg="#a6e3a1",
            font=("Segoe UI", 10, "bold"),
            anchor="w",
        ).grid(row=0, column=1, sticky="ew", padx=(6, 0))

        txt_sql_ok = self._crear_caja_texto(
            comparador,
            item.get("consulta_correcta", ""),
            height=6,
            fg="#a6e3a1",
            font=("Consolas", 10),
            wrap=tk.WORD,
        )
        txt_sql_ok.grid(row=1, column=1, sticky="nsew", padx=(6, 0), pady=(3, 8))

        tk.Label(
            comparador,
            text="📊 Resultado de la Consulta Correcta (Esperado):",
            bg="#181825",
            fg="#89dceb",
            font=("Segoe UI", 10, "bold"),
            anchor="w",
        ).grid(row=2, column=1, sticky="ew", padx=(6, 0))

        txt_res_ok = self._crear_caja_texto(
            comparador,
            formatear_resultado_motor(item.get("resultado_consulta_correcta")),
            height=8,
            fg="#cdd6f4",
            font=("Consolas", 9),
        )
        txt_res_ok.grid(row=3, column=1, sticky="nsew", padx=(6, 0), pady=(3, 8))

        # Panel inferior: Diagnóstico pedagógico que servirá de target en el fine-tuning
        tk.Label(
            tab_frame,
            text="Diagnóstico Pedagógico y Descripción de Fallas:",
            bg="#181825",
            fg="#f9e2af",
            font=("Segoe UI", 10, "bold"),
            anchor="w",
        ).pack(fill=tk.X)

        desc = item.get("descripcion_error", "").strip()
        diag = item.get("diagnostico_detallado", "").strip()
        texto_pedagogico = f"Resumen: {desc}\n\nExplicación detallada:\n{diag}" if desc else diag

        txt_diag = self._crear_caja_texto(
            tab_frame,
            texto_pedagogico,
            height=6,
            fg="#cdd6f4",
            font=("Segoe UI", 10),
            wrap=tk.WORD,
        )
        txt_diag.pack(fill=tk.X, pady=(4, 0))

    def _construir_pestana_bd(self, base: dict):
        """Última pestaña: Resumen de tablas, claves y DDL completo de la base de datos."""
        ddl_raw = base.get("esquema_ddl", "Sin esquema DDL en este registro.")
        contenido_bd = analizar_estructura_ddl(str(ddl_raw))

        schema_frame = tk.Frame(self.notebook, bg="#181825", padx=14, pady=12)
        self.notebook.add(schema_frame, text="🗄️ Base de Datos (Tablas y Relaciones)")

        tk.Label(
            schema_frame,
            text=f"Esquema Relacional Completo — {base.get('base_de_datos', 'N/A')}:",
            bg="#181825",
            fg="#89b4fa",
            font=("Segoe UI", 10, "bold"),
            anchor="w",
        ).pack(fill=tk.X)

        txt_schema = self._crear_caja_texto(
            schema_frame,
            contenido_bd,
            height=25,
            fg="#cdd6f4",
            font=("Consolas", 10),
            wrap=tk.NONE,
        )
        txt_schema.pack(fill=tk.BOTH, expand=True, pady=(6, 0))

    def mostrar_aleatorio(self):
        """Elige un grupo de semilla al azar y reconstruye todas las pestañas."""
        idx = random.randint(0, len(self.grupos) - 1)
        _, items = self.grupos[idx]
        base = items[0]

        seed_num = base.get("seed_id", idx + 1)
        self.lbl_info_idx.config(
            text=f"Seed #{seed_num} (Grupo {idx + 1} de {len(self.grupos)})"
        )

        db_id = base.get("base_de_datos", "N/A")
        dificultad = base.get("dificultad", "N/A")
        enunciado = base.get("enunciado", "Sin enunciado")

        self.lbl_db_diff.config(
            text=(
                f"Base de datos: {db_id}   |   Dificultad: {dificultad}   |"
                f"   Instancias asociadas: {len(items)}"
            )
        )
        self.lbl_pregunta.config(text=f"Enunciado: {enunciado}")

        for tab in self.notebook.tabs():
            self.notebook.forget(tab)

        semilla_valida = next((it for it in items if it.get("es_valida") is True or not extraer_errores(it)), None)
        variantes_error = [it for it in items if it is not semilla_valida]

        if semilla_valida:
            self._construir_pestana_semilla(semilla_valida)
        else:
            self._construir_pestana_semilla(base)

        for i, item_err in enumerate(variantes_error, start=1):
            errores = extraer_errores(item_err) or ["ERROR"]
            self._construir_pestana_error(item_err, errores, i)

        self._construir_pestana_bd(base)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspector visual de semillas y diagnósticos SQL de Titin-LLM.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_ARCHIVO_JSONL,
        help="Ruta al archivo JSONL a visualizar (por defecto data/processed/dataset_1000_titin.jsonl).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if not args.dataset.exists():
        messagebox.showerror("Error", f"No se encontró:\n{args.dataset}")
    else:
        grupos_semillas = agrupar_por_semilla(args.dataset)
        if not grupos_semillas:
            messagebox.showwarning(
                "Dataset vacío", "No se encontraron instancias válidas."
            )
        else:
            app_root = tk.Tk()
            VisorRandomApp(app_root, grupos_semillas)
            app_root.mainloop()