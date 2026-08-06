"""
Procesador Autónomo de PDFs (Oficios / Documentos Oficiales)
==============================================================
Arquitectura: loop DETERMINÍSTICO en Python (no lo controla la IA).
El modelo local (Ollama) se usa ÚNICAMENTE para extraer campos
estructurados (dependencia, registro, fecha, resumen) a partir del
texto ya leído del PDF, respondiendo en JSON forzado.

Ventajas frente a la versión anterior (tool-calling autónomo):
- Sin loops infinitos: el flujo (listar -> leer -> extraer -> guardar)
  lo decide el código, no un modelo de 7B.
- Reintentos limitados por archivo, con fallback a "REVISAR MANUAL".
- Timeout real en las llamadas al modelo (evita cuelgues).
- Checkpoint en disco (estado.json) para reanudar lotes grandes sin
  reprocesar ni perder avance si el script se detiene a la mitad.
- Lee más allá de las primeras 5 páginas cuando es necesario, con
  límite configurable y aviso explícito si se truncó el texto.
- Separación clara entre registros OK y registros que requieren
  revisión manual (columna "Estado" en el CSV).
"""

import os
import json
import csv
import time
import io
import shutil
import concurrent.futures
import ollama
from pypdf import PdfReader

import fitz  # PyMuPDF
from PIL import Image
import pytesseract

# ==============================================================================
# CONFIGURACIÓN
# ==============================================================================

CARPETA_PDFS = os.environ.get('CARPETA_PDFS', './pdfs_entrada')
CARPETA_RESULTADOS = os.environ.get('CARPETA_RESULTADOS', './resultados')
RUTA_CSV = os.path.join(CARPETA_RESULTADOS, 'registro_documentos.csv')
RUTA_ESTADO = os.path.join(CARPETA_RESULTADOS, 'estado.json')

MODELO = os.environ.get('OLLAMA_MODELO', 'qwen2.5:7b')
HOST_OLLAMA = os.environ.get('OLLAMA_HOST', 'http://127.0.0.1:11434')

MAX_PAGINAS_TEXTO = 15          # páginas a intentar leer con extracción digital
MAX_PAGINAS_OCR = 8             # páginas a pasar por OCR si es escaneo (más caro)
MAX_CARACTERES_TEXTO = 6000     # tope de texto que se manda al modelo (bajado para acelerar inferencia en CPU)
MAX_INTENTOS_POR_ARCHIVO = 2    # reintentos antes de marcar como manual
TIMEOUT_LLM_SEGUNDOS = 240      # timeout por llamada al modelo (incluye posible recarga del modelo en RAM)
TIMEOUT_OCR_SEGUNDOS = 120      # timeout por archivo en OCR
KEEP_ALIVE_MODELO = '30m'       # evita que Ollama descargue el modelo de RAM entre archivos (clave en lotes grandes)

# --- Configuración de Tesseract (multiplataforma) ---
# 1) Si TESSERACT_CMD está en el entorno (.env / variable de sistema), se usa esa.
# 2) Si no, se busca "tesseract" en el PATH del sistema (típico en Linux/Mac con brew/apt).
# 3) Si tampoco se encuentra, se intenta la ruta default de instalador en Windows.
_ruta_tesseract_env = os.environ.get('TESSERACT_CMD')
_ruta_tesseract_path = shutil.which('tesseract')
_ruta_tesseract_windows = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

if _ruta_tesseract_env:
    pytesseract.pytesseract.tesseract_cmd = _ruta_tesseract_env
elif _ruta_tesseract_path:
    pytesseract.pytesseract.tesseract_cmd = _ruta_tesseract_path
elif os.path.exists(_ruta_tesseract_windows):
    pytesseract.pytesseract.tesseract_cmd = _ruta_tesseract_windows
# Si ninguna se encuentra, se deja el default de pytesseract; fallará con un
# error claro al primer intento de OCR, indicando que hay que instalar Tesseract.

_tessdata_env = os.environ.get('TESSDATA_PREFIX')
if _tessdata_env:
    os.environ['TESSDATA_PREFIX'] = _tessdata_env
elif os.name == 'nt' and os.path.exists(r'C:\Program Files\Tesseract-OCR\tessdata'):
    os.environ['TESSDATA_PREFIX'] = r'C:\Program Files\Tesseract-OCR\tessdata'
# En Linux/Mac normalmente no hace falta fijar TESSDATA_PREFIX si Tesseract
# se instaló con el paquete de idiomas (tesseract-ocr-spa / tesseract-lang).


# ==============================================================================
# ESTADO / CHECKPOINT
# ==============================================================================

def cargar_estado():
    """Carga el registro de archivos ya intentados (éxito o fallo) para no repetir trabajo entre ejecuciones."""
    if os.path.exists(RUTA_ESTADO):
        try:
            with open(RUTA_ESTADO, 'r', encoding='utf-8') as f:
                return json.load(f)
        except (json.JSONDecodeError, PermissionError):
            print("⚠️  No se pudo leer estado.json, se reconstruirá desde cero.")
    return {}


def guardar_estado(estado):
    os.makedirs(CARPETA_RESULTADOS, exist_ok=True)
    try:
        with open(RUTA_ESTADO, 'w', encoding='utf-8') as f:
            json.dump(estado, f, ensure_ascii=False, indent=2)
    except PermissionError:
        print("⚠️  No se pudo escribir estado.json (¿archivo abierto?). Continuando sin checkpoint en este ciclo.")


# ==============================================================================
# LECTURA DE PDF (texto digital -> fallback OCR)
# ==============================================================================

def _extraer_texto_digital(reader, num_paginas):
    texto = ""
    limite = min(MAX_PAGINAS_TEXTO, num_paginas)
    for i in range(limite):
        try:
            texto += (reader.pages[i].extract_text() or "")
        except Exception:
            continue
    return texto.strip(), (limite < num_paginas)


def _extraer_texto_ocr(ruta, num_paginas):
    texto_ocr = ""
    doc = fitz.open(ruta)
    try:
        limite = min(MAX_PAGINAS_OCR, len(doc))
        for i in range(limite):
            pagina = doc.load_page(i)
            pix = pagina.get_pixmap(dpi=200)
            img = Image.open(io.BytesIO(pix.tobytes()))
            texto_ocr += pytesseract.image_to_string(img, lang='spa')
        truncado = limite < num_paginas
    finally:
        doc.close()
    return texto_ocr.strip(), truncado


def leer_pdf(nombre_archivo):
    """
    Lee un PDF (texto digital, con fallback a OCR si hace falta).
    Devuelve un dict — nunca lanza excepción hacia afuera (todo capturado).
    Claves: ok (bool), paginas, texto, truncado, motivo (si ok=False)
    """
    ruta = os.path.join(CARPETA_PDFS, nombre_archivo)

    if not os.path.exists(ruta):
        return {"ok": False, "motivo": "archivo_no_encontrado", "paginas": 0, "texto": ""}

    try:
        reader = PdfReader(ruta)
        num_paginas = len(reader.pages)
    except Exception as e:
        return {"ok": False, "motivo": f"pdf_corrupto: {str(e)[:150]}", "paginas": 0, "texto": ""}

    try:
        texto, truncado = _extraer_texto_digital(reader, num_paginas)
    except Exception as e:
        texto, truncado = "", False

    if len(texto) >= 30:
        return {"ok": True, "paginas": num_paginas, "texto": texto[:MAX_CARACTERES_TEXTO], "truncado": truncado}

    # Fallback OCR, con timeout usando un hilo separado
    print(f"  👁️  '{nombre_archivo}' parece escaneo. Intentando OCR (timeout {TIMEOUT_OCR_SEGUNDOS}s)...")
    inicio_ocr = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(_extraer_texto_ocr, ruta, num_paginas)
        try:
            texto_ocr, truncado_ocr = future.result(timeout=TIMEOUT_OCR_SEGUNDOS)
        except concurrent.futures.TimeoutError:
            return {"ok": False, "motivo": "ocr_timeout", "paginas": num_paginas, "texto": ""}
        except Exception as e:
            return {"ok": False, "motivo": f"ocr_error: {str(e)[:150]}", "paginas": num_paginas, "texto": ""}
    print(f"    ⏱️  OCR: {time.time() - inicio_ocr:.1f}s ({len(texto_ocr)} caracteres extraídos)")

    if len(texto_ocr) < 30:
        return {"ok": False, "motivo": "documento_ilegible_tras_ocr", "paginas": num_paginas, "texto": ""}

    return {"ok": True, "paginas": num_paginas, "texto": texto_ocr[:MAX_CARACTERES_TEXTO], "truncado": truncado_ocr}


# ==============================================================================
# EXTRACCIÓN DE CAMPOS VÍA LLM (JSON forzado, sin tool-calling, con timeout)
# ==============================================================================

PROMPT_EXTRACCION = """Eres un asistente que extrae metadatos de oficios y documentos oficiales mexicanos.
Del siguiente texto, extrae EXCLUSIVAMENTE estos campos y responde SOLO con un objeto JSON válido,
sin texto adicional, sin markdown, sin explicaciones. Si un dato no aparece en el texto, usa
"No identificado" — NUNCA inventes un valor:

{{
  "dependencia": "nombre de la dependencia u órgano emisor, o 'No identificado'",
  "numero_dictamen_registro": "número de dictamen o de registro (ej. 'DICT-045/2024'), o 'No identificado'",
  "numero_oficio": "número de oficio, distinto del dictamen/registro si el documento lo distingue, o 'No identificado'",
  "anio": "año del documento (4 dígitos) tomado de la fecha o del folio, o 'No identificado'",
  "fecha": "fecha de emisión o registro en formato DD/MM/AAAA si es posible, o 'No identificado'",
  "resumen": "resumen breve (máx 40 palabras) del contenido relevante"
}}

TEXTO DEL DOCUMENTO:
{texto}
"""

PROMPT_VALIDACION = """Eres un revisor de calidad. Te doy un texto fuente y un JSON con datos que otro
proceso extrajo de ese texto. Verifica cada campo contra el texto:
- Si el valor SÍ aparece o se infiere razonablemente del texto, consérvalo tal cual.
- Si el valor NO aparece en el texto o es una alucinación (dato inventado que no está en el texto),
  cámbialo a "No identificado".
- No agregues campos nuevos ni cambies el formato de las llaves.

Responde SOLO con el JSON corregido, mismas llaves, sin texto adicional ni explicaciones.

JSON A REVISAR:
{json_extraido}

TEXTO FUENTE:
{texto}
"""

CAMPOS_ESPERADOS = {"dependencia", "numero_dictamen_registro", "numero_oficio", "anio", "fecha", "resumen"}


def _llamar_llm(client, prompt):
    inicio = time.time()
    respuesta = client.chat(
        model=MODELO,
        format='json',
        messages=[{'role': 'user', 'content': prompt}],
        options={'num_ctx': 8192, 'temperature': 0.0},
        keep_alive=KEEP_ALIVE_MODELO
    )
    duracion = time.time() - inicio
    print(f"    ⏱️  Llamada al modelo: {duracion:.1f}s")
    contenido = respuesta['message']['content']
    return json.loads(contenido)


def _llamar_llm_con_timeout(client, prompt, motivo_timeout, motivo_json_invalido):
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(_llamar_llm, client, prompt)
        try:
            return {"ok": True, "datos": future.result(timeout=TIMEOUT_LLM_SEGUNDOS)}
        except concurrent.futures.TimeoutError:
            return {"ok": False, "motivo": motivo_timeout}
        except json.JSONDecodeError:
            return {"ok": False, "motivo": motivo_json_invalido}
        except Exception as e:
            return {"ok": False, "motivo": f"llm_error: {str(e)[:150]}"}


def extraer_campos(client, texto):
    """
    Primera llamada al LLM: extrae los campos estructurados del texto.
    Devuelve dict con ok=True y los campos, o ok=False y un motivo.
    """
    resultado = _llamar_llm_con_timeout(
        client, PROMPT_EXTRACCION.format(texto=texto),
        motivo_timeout="llm_timeout", motivo_json_invalido="llm_json_invalido"
    )
    if not resultado["ok"]:
        return resultado

    campos = resultado["datos"]
    if not CAMPOS_ESPERADOS.issubset(campos.keys()):
        return {"ok": False, "motivo": "llm_campos_incompletos"}

    return {"ok": True, **campos}


def validar_campos(client, texto, campos_extraidos):
    """
    Segunda llamada (sanity check): revisa los campos extraídos contra el texto
    fuente y corrige a 'No identificado' cualquier dato que no esté respaldado
    por el texto (alucinaciones). Si esta llamada falla, se conservan los
    campos originales sin bloquear el guardado (la validación es un extra,
    no un requisito para avanzar).
    """
    json_extraido = json.dumps(
        {k: campos_extraidos[k] for k in CAMPOS_ESPERADOS}, ensure_ascii=False
    )
    resultado = _llamar_llm_con_timeout(
        client, PROMPT_VALIDACION.format(json_extraido=json_extraido, texto=texto),
        motivo_timeout="validacion_timeout", motivo_json_invalido="validacion_json_invalido"
    )

    if not resultado["ok"]:
        print(f"  ⚠️  Sanity check no disponible ({resultado['motivo']}), se conservan datos originales.")
        return {"ok": True, "validado": False, **campos_extraidos}

    campos_validados = resultado["datos"]
    if not CAMPOS_ESPERADOS.issubset(campos_validados.keys()):
        print("  ⚠️  Sanity check devolvió campos incompletos, se conservan datos originales.")
        return {"ok": True, "validado": False, **campos_extraidos}

    return {"ok": True, "validado": True, **campos_validados}


# ==============================================================================
# GUARDADO EN CSV (con columna de Estado y reintento simple ante Excel abierto)
# ==============================================================================

def guardar_registro(archivo_origen, dependencia="No identificado",
                      numero_dictamen_registro="No identificado", numero_oficio="No identificado",
                      anio="No identificado", fecha="No identificado", paginas=0,
                      resumen="Sin resumen", estado="OK", truncado=False, validado=False):
    os.makedirs(CARPETA_RESULTADOS, exist_ok=True)
    file_exists = os.path.exists(RUTA_CSV)
    consecutivo = 1

    if file_exists:
        try:
            with open(RUTA_CSV, 'r', encoding='utf-8-sig') as f:
                filas = list(csv.reader(f))
                if len(filas) > 1:
                    consecutivo = len(filas)
        except PermissionError:
            return False  # el llamador decide el reintento

    for intento in range(3):
        try:
            with open(RUTA_CSV, 'a', newline='', encoding='utf-8-sig') as f:
                writer = csv.writer(f)
                if not file_exists:
                    writer.writerow([
                        "Consecutivo", "Archivo de Origen", "Estado", "Dependencia / Órgano",
                        "No. Dictamen/Registro", "No. Oficio", "Año", "Fecha", "Páginas",
                        "Texto truncado", "Sanity check OK", "Información Relevante"
                    ])
                writer.writerow([
                    consecutivo, archivo_origen, estado, dependencia,
                    numero_dictamen_registro, numero_oficio, anio, fecha, paginas,
                    "Sí" if truncado else "No", "Sí" if validado else "No", resumen
                ])
            return True
        except PermissionError:
            print(f"  ❌ CSV abierto en Excel. Ciérralo. Reintentando en 5s ({intento + 1}/3)...")
            time.sleep(5)

    return False


# ==============================================================================
# LISTADO DE PENDIENTES
# ==============================================================================

def listar_pendientes(estado):
    if not os.path.exists(CARPETA_PDFS):
        return []
    todos = [f for f in os.listdir(CARPETA_PDFS) if f.lower().endswith('.pdf')]
    return [f for f in todos if estado.get(f, {}).get('estado') != 'procesado']


# ==============================================================================
# PROCESAMIENTO DE UN ARCHIVO
# ==============================================================================

def procesar_archivo(client, nombre_archivo, estado):
    intentos_previos = estado.get(nombre_archivo, {}).get('intentos', 0)

    if intentos_previos >= MAX_INTENTOS_POR_ARCHIVO:
        # Ya se agotaron los intentos en una corrida anterior; se marca manual y se cierra.
        guardar_registro(
            archivo_origen=nombre_archivo, estado="REVISAR MANUAL",
            resumen=f"Excedió {MAX_INTENTOS_POR_ARCHIVO} intentos. Último motivo: "
                    f"{estado.get(nombre_archivo, {}).get('ultimo_motivo', 'desconocido')}"
        )
        estado[nombre_archivo] = {"estado": "procesado", "intentos": intentos_previos}
        return

    print(f"\n📄 Procesando: {nombre_archivo} (intento {intentos_previos + 1}/{MAX_INTENTOS_POR_ARCHIVO})")

    lectura = leer_pdf(nombre_archivo)

    if not lectura["ok"]:
        intentos_previos += 1
        estado[nombre_archivo] = {
            "estado": "procesado" if intentos_previos >= MAX_INTENTOS_POR_ARCHIVO else "pendiente",
            "intentos": intentos_previos,
            "ultimo_motivo": lectura["motivo"]
        }
        if intentos_previos >= MAX_INTENTOS_POR_ARCHIVO:
            guardar_registro(
                archivo_origen=nombre_archivo, estado="REVISAR MANUAL",
                paginas=lectura.get("paginas", 0),
                resumen=f"No se pudo leer el PDF. Motivo: {lectura['motivo']}"
            )
            print(f"  ⚠️  Marcado como REVISAR MANUAL: {lectura['motivo']}")
        else:
            print(f"  ⚠️  Falló lectura ({lectura['motivo']}), se reintentará en próxima corrida.")
        return

    extraccion = extraer_campos(client, lectura["texto"])

    if not extraccion["ok"]:
        intentos_previos += 1
        estado[nombre_archivo] = {
            "estado": "procesado" if intentos_previos >= MAX_INTENTOS_POR_ARCHIVO else "pendiente",
            "intentos": intentos_previos,
            "ultimo_motivo": extraccion["motivo"]
        }
        if intentos_previos >= MAX_INTENTOS_POR_ARCHIVO:
            guardar_registro(
                archivo_origen=nombre_archivo, estado="REVISAR MANUAL",
                paginas=lectura.get("paginas", 0), truncado=lectura.get("truncado", False),
                resumen=f"Texto leído pero el modelo no pudo extraer campos. Motivo: {extraccion['motivo']}"
            )
            print(f"  ⚠️  Marcado como REVISAR MANUAL: {extraccion['motivo']}")
        else:
            print(f"  ⚠️  Falló extracción LLM ({extraccion['motivo']}), se reintentará en próxima corrida.")
        return

    guardado_ok = guardar_registro(
        archivo_origen=nombre_archivo, estado="OK",
        dependencia=extraccion["dependencia"],
        numero_dictamen_registro=extraccion["numero_dictamen_registro"],
        numero_oficio=extraccion["numero_oficio"],
        anio=extraccion["anio"],
        fecha=extraccion["fecha"],
        paginas=lectura["paginas"],
        resumen=extraccion["resumen"],
        truncado=lectura.get("truncado", False),
        validado=False
    )

    if guardado_ok:
        estado[nombre_archivo] = {"estado": "procesado", "intentos": intentos_previos + 1}
        print(f"  ✅ Guardado correctamente.")
    else:
        # No se pudo escribir en el CSV (Excel abierto tras 3 reintentos internos).
        # No se marca como procesado -> se reintentará en la siguiente corrida.
        print(f"  ❌ No se pudo guardar en CSV. Se reintentará en la próxima corrida.")


# ==============================================================================
# MODO SEPARADO: REVISIÓN MANUAL CON SANITY CHECK
# ==============================================================================
# Se ejecuta aparte (python procesador_pdfs.py --revisar-manual), no dentro
# del lote normal, precisamente para no duplicar el costo de LLM+RAM en cada
# archivo. Solo toca las filas del CSV con Estado == "REVISAR MANUAL", que
# normalmente son pocas comparadas con el total del lote.

def _leer_filas_csv():
    if not os.path.exists(RUTA_CSV):
        return None, []
    with open(RUTA_CSV, 'r', encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        return reader.fieldnames, list(reader)


def _escribir_filas_csv(fieldnames, filas):
    for intento in range(3):
        try:
            with open(RUTA_CSV, 'w', encoding='utf-8-sig', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(filas)
            return True
        except PermissionError:
            print(f"  ❌ CSV abierto en Excel. Ciérralo. Reintentando en 5s ({intento + 1}/3)...")
            time.sleep(5)
    return False


def ejecutar_revision_manual():
    print("🔎 Iniciando revisión manual (sanity check) sobre filas 'REVISAR MANUAL'...\n")

    fieldnames, filas = _leer_filas_csv()
    if fieldnames is None:
        print("✅ No existe el CSV todavía, nada que revisar.")
        return

    pendientes_revision = [f for f in filas if f.get("Estado") == "REVISAR MANUAL"]
    if not pendientes_revision:
        print("✅ No hay filas marcadas como 'REVISAR MANUAL'.")
        return

    print(f"📋 {len(pendientes_revision)} fila(s) por revisar.\n")
    client = ollama.Client(host=HOST_OLLAMA)

    for i, fila in enumerate(pendientes_revision, 1):
        archivo_origen = fila["Archivo de Origen"]
        print(f"--- [{i}/{len(pendientes_revision)}] {archivo_origen} ---")

        lectura = leer_pdf(archivo_origen)
        if not lectura["ok"]:
            print(f"  ⚠️  Sigue sin poder leerse ({lectura['motivo']}). Se deja en REVISAR MANUAL.")
            fila["Información Relevante"] = f"[Revisión] Sigue fallando la lectura: {lectura['motivo']}"
            continue

        extraccion = extraer_campos(client, lectura["texto"])
        if not extraccion["ok"]:
            print(f"  ⚠️  Extracción sigue fallando ({extraccion['motivo']}). Se deja en REVISAR MANUAL.")
            fila["Información Relevante"] = f"[Revisión] Extracción falló de nuevo: {extraccion['motivo']}"
            continue

        # Aquí sí vale la pena el costo extra: es una fila puntual, no todo el lote.
        validacion = validar_campos(client, lectura["texto"], extraccion)

        fila["Estado"] = "OK (revisado)"
        fila["Dependencia / Órgano"] = validacion["dependencia"]
        fila["No. Dictamen/Registro"] = validacion["numero_dictamen_registro"]
        fila["No. Oficio"] = validacion["numero_oficio"]
        fila["Año"] = validacion["anio"]
        fila["Fecha"] = validacion["fecha"]
        fila["Páginas"] = lectura["paginas"]
        fila["Texto truncado"] = "Sí" if lectura.get("truncado") else "No"
        fila["Sanity check OK"] = "Sí" if validacion["validado"] else "No"
        fila["Información Relevante"] = validacion["resumen"]
        print("  ✅ Revisado y actualizado.")

    if _escribir_filas_csv(fieldnames, filas):
        print(f"\n🏁 Revisión manual finalizada. CSV actualizado: {RUTA_CSV}")
    else:
        print("\n❌ No se pudo escribir el CSV actualizado (¿archivo abierto en Excel?).")


# ==============================================================================
# CICLO PRINCIPAL
# ==============================================================================

def ejecutar():
    print("🚀 Iniciando procesamiento por lotes (flujo determinístico)...\n")

    estado = cargar_estado()
    pendientes = listar_pendientes(estado)

    if not pendientes:
        print("✅ No hay archivos pendientes por procesar.")
        return

    print(f"📋 {len(pendientes)} archivo(s) pendientes en este lote.\n")

    client = ollama.Client(host=HOST_OLLAMA)

    for i, nombre_archivo in enumerate(pendientes, 1):
        print(f"--- [{i}/{len(pendientes)}] ---")
        try:
            procesar_archivo(client, nombre_archivo, estado)
        except Exception as e:
            # Escudo final: cualquier fallo no anticipado no debe tumbar el lote completo.
            print(f"  ❌ Error inesperado con '{nombre_archivo}': {str(e)[:150]}")
            intentos_previos = estado.get(nombre_archivo, {}).get('intentos', 0) + 1
            estado[nombre_archivo] = {
                "estado": "procesado" if intentos_previos >= MAX_INTENTOS_POR_ARCHIVO else "pendiente",
                "intentos": intentos_previos,
                "ultimo_motivo": f"excepcion_no_capturada: {str(e)[:100]}"
            }
            if intentos_previos >= MAX_INTENTOS_POR_ARCHIVO:
                guardar_registro(
                    archivo_origen=nombre_archivo, estado="REVISAR MANUAL",
                    resumen=f"Excepción no capturada: {str(e)[:150]}"
                )
        finally:
            guardar_estado(estado)  # checkpoint tras cada archivo, no solo al final

    print("\n🏁 Lote finalizado.")
    procesados_ok = sum(1 for v in estado.values() if v.get("estado") == "procesado")
    print(f"   Total en estado.json: {procesados_ok} archivo(s) marcados como procesados.")
    print(f"   Revisa '{RUTA_CSV}' (columna 'Estado') para ver cuáles requieren revisión manual.")
    print(f"   Cuando quieras, corre: python procesador_pdfs.py --revisar-manual")


if __name__ == '__main__':
    import sys
    if '--revisar-manual' in sys.argv:
        ejecutar_revision_manual()
    else:
        ejecutar()
