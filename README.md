# Chatbot UPQ: clasificación de intenciones con aprendizaje supervisado

Sistema local de recuperación y clasificación de texto que responde preguntas frecuentes sobre información general y oficial de la **Universidad Politécnica de Querétaro (UPQ)**. El modelo se entrena con aprendizaje supervisado sobre un corpus propio, usa vectorización **TF-IDF** y se integra en una interfaz de chat hecha con **Streamlit**, con un *fallback* por umbral de confianza para las preguntas que no reconoce.

> Proyecto de la *Tarea Especial 2/2: Modelo matemático de ML con aprendizaje supervisado para el manejo y recuperación de información oficial de la UPQ*.
> Todo se ejecuta localmente con librerías de código abierto (scikit-learn, pandas, numpy). No usa APIs comerciales ni servicios en la nube (Dialogflow, Botpress, etc.).

---

## Integrantes

- Daniel Alexandro Castelo Castillo
- Juan Manuel Rodríguez Guerrero
- Luis Eduardo Arias García

---

## Estructura del repositorio

```
.
├── data/
│   └── corpus_upq.csv          # Dataset final: texto, intención y respuesta oficial
├── models/
│   ├── modelo.pkl              # Clasificador seleccionado (entrenado)
│   └── vectorizador.pkl        # Vectorizador TF-IDF ajustado
├── notebooks/
│   └── entrenamiento.ipynb     # Ciclo de vida completo del modelo
├── app.py                      # Interfaz de chat en Streamlit
├── requirements.txt            # Dependencias del entorno virtual
└── README.md
```

---

## Corpus de datos

Archivo: `data/corpus_upq.csv`

| Columna | Descripción |
|---|---|
| `texto` | Variante de la pregunta del usuario |
| `intencion` | Etiqueta de la categoría a la que pertenece la pregunta |
| `respuesta` | Respuesta oficial de la UPQ asociada a la intención |

- **Intenciones:** _N_ categorías (mínimo 10–15).
- **Variantes:** al menos 20 preguntas por intención.
- **Total de registros:** _N_ filas.

Intenciones incluidas (ejemplo, ajustar a las reales):

| Intención | Ejemplo de pregunta |
|---|---|
| `admision` | ¿Cuándo sale la convocatoria de nuevo ingreso? |
| `carreras` | ¿Qué ingenierías ofrece la UPQ? |
| `ubicacion` | ¿Dónde está la universidad? |
| `horarios_servicios` | ¿A qué hora abre servicios escolares? |
| `becas` | ¿Qué becas hay disponibles? |
| `estadias` | ¿Cómo funcionan las estadías? |
| `titulacion` | ¿Qué necesito para titularme? |
| `pagos` | ¿Cuánto cuesta la reinscripción? |
| `calendario` | ¿Cuándo empiezan las vacaciones? |
| `contacto` | ¿Cuál es el teléfono de la universidad? |
| `saludo` | Hola, buenos días |
| `despedida` | Gracias, adiós |

---

## Pipeline del modelo

1. **Carga del CSV** con pandas.
2. **Preprocesamiento:** minúsculas, eliminación de acentos, signos de puntuación, números y espacios extra (y *stopwords* en español, si aplica).
3. **División train/test** estratificada (`train_test_split`, `test_size=0.2`, `stratify=y`, `random_state=42`).
4. **Vectorización TF-IDF** (`TfidfVectorizer`) ajustada solo con el conjunto de entrenamiento.
5. **Entrenamiento y comparación** de dos algoritmos supervisados con los mismos datos y el mismo procedimiento de evaluación.
6. **Evaluación:** precisión, recall, F1-score (macro y ponderado) y matriz de confusión de cada modelo.
7. **Selección y exportación** del mejor modelo a `modelo.pkl` y del vectorizador a `vectorizador.pkl` con `joblib`.

### Comparativa de algoritmos

| Métrica | Modelo A (ej. SVM lineal) | Modelo B (ej. Naive Bayes) |
|---|---|---|
| Accuracy | _0.00_ | _0.00_ |
| Precisión (macro) | _0.00_ | _0.00_ |
| Recall (macro) | _0.00_ | _0.00_ |
| **F1-score (macro)** | _0.00_ | _0.00_ |

**Modelo seleccionado:** _Nombre del modelo_.
**Justificación:** _Explicar por qué se eligió (mejor F1 macro, menos confusiones entre intenciones parecidas, probabilidades confiables para el umbral de fallback, etc.)._

Las matrices de confusión y el análisis de errores están en `notebooks/entrenamiento.ipynb`.

---

## Lógica de fallback

`app.py` solo carga el modelo y el vectorizador, recibe el mensaje del usuario, lo preprocesa igual que en el entrenamiento y predice la intención.

- Si la confianza de la predicción (`predict_proba`, o la función de decisión normalizada en el caso de SVM) es **mayor o igual al umbral** (`UMBRAL = 0.__`), el bot devuelve la respuesta oficial de esa intención.
- Si es **menor al umbral**, devuelve un mensaje de *fallback*, por ejemplo:
  > "No estoy seguro de haber entendido tu pregunta. ¿Puedes reformularla? También puedes consultar www.upq.mx."

El umbral se eligió probando con preguntas fuera del dominio (_explicar brevemente el criterio_).

---

## Requisitos

- Python **3.10** o superior
- pip
- Git

Dependencias principales (ver `requirements.txt`): `pandas`, `numpy`, `scikit-learn`, `joblib`, `matplotlib`, `seaborn`, `streamlit`, `jupyter`.

---

## Instalación paso a paso

### 1. Clonar el repositorio

```bash
git clone https://github.com/<usuario>/<repositorio>.git
cd <repositorio>
```

### 2. Crear y activar el entorno virtual

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**Linux / macOS:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Instalar dependencias

```bash
pip install -r requirements.txt
```

---

## Entrenamiento del modelo

> Los archivos `models/modelo.pkl` y `models/vectorizador.pkl` ya vienen incluidos, así que este paso solo es necesario si quieres reentrenar o modificar el corpus.

**Opción A: Jupyter (recomendada para ver todo el proceso)**

```bash
jupyter notebook notebooks/entrenamiento.ipynb
```

Ejecuta todas las celdas en orden (*Kernel → Restart & Run All*). Al terminar se regeneran los `.pkl` dentro de `models/`.

**Opción B: ejecutar el notebook desde la terminal**

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/entrenamiento.ipynb
```

---

## Levantar la interfaz

Con el entorno virtual activado, desde la raíz del proyecto:

```bash
streamlit run app.py
```

Se abre automáticamente en el navegador en `http://localhost:8501`. Escribe una pregunta en el chat, por ejemplo:

- "¿Qué carreras hay en la UPQ?"
- "¿Cuándo es el proceso de admisión?"
- "¿Cómo pido una beca?"

Para detener el servidor: `Ctrl + C` en la terminal.

---

## Solución de problemas

| Problema | Solución |
|---|---|
| `FileNotFoundError: modelo.pkl` | Ejecuta `streamlit run app.py` desde la raíz del repo o vuelve a correr el notebook. |
| PowerShell no deja activar el entorno | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
| Error de versión al cargar los `.pkl` | Reinstala con `pip install -r requirements.txt` (la versión de scikit-learn debe coincidir con la del entrenamiento). |
| `streamlit: command not found` | Verifica que el entorno virtual esté activado o usa `python -m streamlit run app.py`. |

---

## Tecnologías

Python · pandas · numpy · scikit-learn · joblib · matplotlib / seaborn · Streamlit · Jupyter

---

## Fuente de la información

Las respuestas del corpus se basan en información pública y oficial de la Universidad Politécnica de Querétaro ([www.upq.mx](https://www.upq.mx)). Este proyecto es académico y no es un canal oficial de la universidad.
