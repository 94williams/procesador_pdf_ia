# Procesador de PDFs con IA local (Ollama)

Script en Python que procesa lotes grandes de PDFs (oficios, dictámenes,
documentos oficiales), extrae texto (digital u OCR si es un escaneo), y usa
un modelo de lenguaje local (vía [Ollama](https://ollama.com)) para extraer
campos estructurados — dependencia, número de dictamen/registro, número de
oficio, año, fecha y resumen — guardándolos en un CSV.

Todo corre en tu máquina, sin mandar datos a ningún servicio externo.

## Características

- **Flujo determinístico**: el orden del proceso lo controla el código, no
  la IA — sin loops infinitos ni comportamiento impredecible.
- **Detección automática de escaneos**: si un PDF no tiene texto digital,
  activa OCR (Tesseract) automáticamente.
- **Reanudable**: guarda un checkpoint (`estado.json`) después de cada
  archivo. Si detienes el script o se corta la luz, al volver a correrlo
  continúa donde se quedó, sin reprocesar nada.
- **Reintentos limitados**: los archivos problemáticos se reintentan un
  número limitado de veces antes de marcarse como `REVISAR MANUAL` en el
  CSV, sin detener el resto del lote.
- **Timeouts reales**: tanto el OCR como las llamadas al modelo tienen
  límite de tiempo, para que un archivo corrupto o un modelo lento no
  cuelgue todo el proceso.
- **Modo de revisión manual opcional**: un segundo modo
  (`--revisar-manual`) reintenta y valida (sanity check) solo los archivos
  que quedaron marcados para revisión — sin duplicar el costo de cómputo en
  el lote completo.

## Requisitos previos

Necesitas instalar **tres cosas** en tu máquina antes de usar el script:

### 1. Python 3.10 o superior

Verifica tu versión:
```bash
python --version
```
Si no lo tienes, descárgalo de [python.org](https://www.python.org/downloads/).

### 2. Ollama + el modelo de IA

Descarga e instala Ollama desde [ollama.com/download](https://ollama.com/download)
(disponible para Windows, Mac y Linux).

Una vez instalado, descarga el modelo que usa el script:
```bash
ollama pull qwen2.5:7b
```

Verifica que Ollama esté corriendo:
```bash
ollama list
```
Deberías ver `qwen2.5:7b` en la lista.

> **Nota de hardware**: este modelo (7B parámetros) corre razonablemente
> bien en CPU, pero si tu máquina tiene GPU compatible (NVIDIA con CUDA, o
> Apple Silicon), Ollama la usa automáticamente y el procesamiento será
> mucho más rápido.

### 3. Tesseract OCR (con idioma español)

Necesario para leer PDFs que son escaneos (imágenes, no texto digital).

**Windows:**
1. Descarga el instalador desde [github.com/UB-Mannheim/tesseract/wiki](https://github.com/UB-Mannheim/tesseract/wiki)
2. Durante la instalación, asegúrate de marcar el idioma **Spanish** en los
   componentes adicionales.
3. Por default se instala en `C:\Program Files\Tesseract-OCR\` — el script
   ya busca ahí automáticamente si no encuentra Tesseract en el PATH.

**Mac (con Homebrew):**
```bash
brew install tesseract tesseract-lang
```

**Linux (Debian/Ubuntu):**
```bash
sudo apt update
sudo apt install tesseract-ocr tesseract-ocr-spa
```

Verifica la instalación:
```bash
tesseract --version
tesseract --list-langs
```
Debes ver `spa` en la lista de idiomas disponibles.

## Instalación del proyecto

```bash
# 1. Clona el repositorio
git clone https://github.com/TU-USUARIO/TU-REPOSITORIO.git
cd TU-REPOSITORIO

# 2. Crea un entorno virtual (recomendado, evita conflictos con otros proyectos)
python -m venv venv

# 3. Actívalo
# En Windows:
venv\Scripts\activate
# En Mac/Linux:
source venv/bin/activate

# 4. Instala las dependencias
pip install -r requirements.txt
```

## Configuración opcional

El script funciona con valores por default (busca PDFs en `./pdfs_entrada`,
guarda resultados en `./resultados`, usa `qwen2.5:7b` en Ollama local, y
busca Tesseract automáticamente en el PATH del sistema).

Si necesitas ajustar algo (por ejemplo, tu instalación de Tesseract está en
una ruta distinta), copia `.env.example` como referencia y define las
variables de entorno antes de correr el script:

**Windows (PowerShell):**
```powershell
$env:TESSERACT_CMD = "C:\Program Files\Tesseract-OCR\tesseract.exe"
```

**Mac/Linux:**
```bash
export TESSERACT_CMD=/opt/homebrew/bin/tesseract
```

Ver `.env.example` para la lista completa de variables ajustables.

## Estructura de carpetas

```
tu-repositorio/
├── procesador_pdfs.py       # El script principal
├── requirements.txt         # Dependencias de Python
├── .env.example              # Ejemplo de configuración opcional
├── .gitignore
├── README.md
├── pdfs_entrada/             # ← Aquí pones los PDFs a procesar (créala tú)
└── resultados/                # ← Se crea sola al correr el script
    ├── registro_documentos.csv
    └── estado.json
```

La carpeta `pdfs_entrada/` **no viene en el repositorio** (está en
`.gitignore`, junto con `resultados/`) — cada quien pone sus propios PDFs
localmente. Créala manualmente después de clonar:

```bash
mkdir pdfs_entrada
```

Y copia ahí los PDFs que quieras procesar.

## Uso

### Procesar un lote de PDFs

1. Coloca tus archivos `.pdf` dentro de `pdfs_entrada/`.
2. Corre:
```bash
python procesador_pdfs.py
```
3. El script procesa cada archivo, muestra el progreso en la terminal, y
   va guardando los resultados en `resultados/registro_documentos.csv`
   conforme avanza (no espera a terminar todo el lote para guardar).

### Agregar más PDFs después

Simplemente copia los nuevos archivos a `pdfs_entrada/` y vuelve a correr
`python procesador_pdfs.py`. El script detecta automáticamente cuáles ya
fueron procesados (usando `estado.json`) y solo procesa los nuevos — no
reprocesa ni duplica nada.

### Revisar archivos marcados como "REVISAR MANUAL"

Después de un lote, revisa la columna **Estado** del CSV. Los archivos que
no se pudieron leer o extraer correctamente después de varios intentos
quedan marcados como `REVISAR MANUAL`.

Para reintentarlos con una validación adicional (sanity check, que compara
lo extraído contra el texto original para detectar posibles errores del
modelo):
```bash
python procesador_pdfs.py --revisar-manual
```
Este modo solo toca esas filas — no vuelve a procesar el lote completo.

### Detener el script a la mitad

Presiona `Ctrl + C` en la terminal. El progreso ya guardado no se pierde
(ver sección "Reanudable" arriba); al volver a correrlo, continúa donde se
quedó.

## Columnas del CSV de salida

| Columna | Descripción |
|---|---|
| Consecutivo | Número secuencial de registro |
| Archivo de Origen | Nombre del PDF procesado |
| Estado | `OK`, `REVISAR MANUAL`, u `OK (revisado)` tras sanity check |
| Dependencia / Órgano | Extraído por el modelo |
| No. Dictamen/Registro | Extraído por el modelo |
| No. Oficio | Extraído por el modelo |
| Año | Extraído por el modelo |
| Fecha | Extraído por el modelo |
| Páginas | Total de páginas del PDF (calculado, no por IA) |
| Texto truncado | Indica si se leyeron todas las páginas o se alcanzó el límite configurado |
| Sanity check OK | `Sí` si pasó por el modo `--revisar-manual` y fue validado |
| Información Relevante | Resumen breve generado por el modelo |

## Solución de problemas

**"No se pudo abrir Tesseract" / errores de OCR:**
Verifica que `tesseract --version` funcione en tu terminal. Si no, revisa
la instalación (sección Requisitos) o define `TESSERACT_CMD` manualmente.

**El CSV no se actualiza / "Permiso denegado":**
Cierra el archivo `registro_documentos.csv` si lo tienes abierto en Excel u
otro programa — el script reintenta automáticamente 3 veces cada 5
segundos, pero necesita que el archivo esté libre.

**Muchos archivos tardan en el paso de OCR o dan `llm_timeout`:**
Es normal en máquinas sin GPU con lotes grandes. Revisa que Ollama no esté
descargando el modelo entre llamadas (el script ya fija `keep_alive='30m'`
para evitarlo). Si tu máquina es muy limitada, puedes ajustar
`MAX_PAGINAS_OCR`, `MAX_CARACTERES_TEXTO` y los timeouts directamente en
las constantes al inicio de `procesador_pdfs.py`.

**Ollama no responde / "connection refused":**
Verifica que Ollama esté corriendo (`ollama list` debe funcionar sin
errores). En algunos sistemas hay que iniciar el servicio manualmente con
`ollama serve` en una terminal aparte.

## Licencia

Este proyecto se distribuye tal cual, sin garantías. Ajusta esta sección
según lo que decidas para tu repositorio (MIT, uso interno, etc.).
