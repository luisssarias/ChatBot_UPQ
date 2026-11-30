# Chatbot UPQ: clasificación de intenciones con aprendizaje supervisado

Sistema local de recuperación y clasificación de texto que responde preguntas frecuentes sobre información general y oficial de la **Universidad Politécnica de Querétaro (UPQ)**. El modelo se entrena con aprendizaje supervisado sobre un corpus propio, usa vectorización **TF-IDF** y se integra en una interfaz de chat hecha con **Streamlit**, con un *fallback* por umbral de confianza para las preguntas que no reconoce.

> Proyecto de la *Tarea Especial 2/2: Modelo matemático de ML con aprendizaje supervisado para el manejo y recuperación de información oficial de la UPQ*.
> Todo se ejecuta localmente con librerías de código abierto (scikit-learn, pandas, numpy). No usa APIs comerciales ni servicios en la nube.

---

## Integrantes

- Daniel Alexandro Castelo Castillo
- Juan Manuel Rodríguez Guerrero
- Luis Eduardo Arias García

---

## Estructura del repositorio

```
.
├── dataset.csv            # Corpus: texto, intencion, respuesta, fuente_url
├── entrenamiento.ipynb    # Ciclo de vida completo del modelo
├── modelo.pkl             # Clasificador seleccionado (Regresión Logística)
├── vectorizador.pkl       # Vectorizador TF-IDF ajustado con los datos de entrenamiento
├── respuestas.json        # Respuesta oficial y fuente de cada intención
├── app.py                 # Interfaz de chat en Streamlit (solo predice)
├── logo_upq.svg           # Logotipo oficial de la UPQ, sin modificar
├── .streamlit/config.toml # Colores de la interfaz
├── requirements.txt       # Dependencias
├── .gitignore             # Archivos que no se suben al repositorio
├── .gitattributes         # Configuración de saltos de línea para Git
└── README.md
```

---

## Corpus de datos

Archivo: `dataset.csv` — **13 intenciones**, **520 preguntas** (40 variantes por intención). Son 12 intenciones con información de la UPQ y una (`fuera_de_alcance`) para temas que el chatbot no cubre.

| Columna | Descripción |
|---|---|
| `texto` | Variante de la pregunta del usuario |
| `intencion` | Etiqueta (clase) de la pregunta |
| `respuesta` | Respuesta oficial asociada a la intención |
| `fuente_url` | Página oficial de la UPQ de donde se tomó la información |

| Intención | Ejemplo de pregunta | Fuente |
|---|---|---|
| `saludo` | Hola, buenos días | upq.mx |
| `carreras` | ¿Qué ingenierías ofrece la UPQ? | upq.mx (menú Carreras) |
| `posgrados` | ¿Qué maestrías tienen? | upq.mx (menú Posgrado) |
| `ubicacion` | ¿Dónde está la universidad? | upq.mx/Institucion/Ubicacion |
| `contacto` | ¿Cuál es el teléfono de la UPQ? | upq.mx (pie de página) |
| `plan_estudios` | ¿Cuánto dura la carrera? | páginas de cada carrera |
| `estadias` | ¿Qué son las estadías? | páginas de cada carrera |
| `tramites` | Perdí mi credencial, ¿qué hago? | upq.mx/ServiciosEstudiantiles |
| `convocatorias` | ¿Hay becas? | upq.mx/ServiciosEstudiantiles |
| `vinculacion` | ¿Tienen bolsa de trabajo? | upq.mx/Institucion/Historia |
| `valores` | ¿Cuáles son los valores de la UPQ? | upq.mx/Institucion/Filosofia |
| `historia` | ¿Cuántos egresados tiene la UPQ? | upq.mx/Institucion/Historia |
| `fuera_de_alcance` | ¿Cuánto cuesta la inscripción? | upq.mx (solo datos de contacto) |

Las respuestas se tomaron del sitio oficial [upq.mx](https://upq.mx) (consultado en noviembre de 2026). Para datos que cambian cada periodo (fechas de becas, reinscripción, calendario), el chatbot no da fechas: remite a la sección oficial de Servicios Estudiantiles.

La duración, los periodos y las estadías se revisaron en las páginas de las 7 carreras y son iguales en todas; en `fuente_url` se dejó la de Ingeniería en Datos e Inteligencia Artificial como ejemplo. La respuesta de `fuera_de_alcance` no da información sobre el tema: solo avisa que no se tiene y da el contacto oficial.

---

## Pipeline del modelo

1. **Carga del CSV** con pandas y revisión (nulos, duplicados, balance de clases).
2. **Limpieza del texto:** minúsculas, eliminación de acentos (se conserva la ñ), signos de puntuación, números y espacios extra. No se quitan *stopwords* porque palabras como "dónde" o "cuánto" ayudan a identificar la intención.
3. **División train/test** estratificada: 75 % / 25 % (`random_state=42`).
4. **Vectorización TF-IDF** con n-gramas de caracteres de 3 a 5 (`analyzer="char_wb"`), ajustada **solo con el conjunto de entrenamiento** (sin fuga de información).
5. **Entrenamiento** de Regresión Logística y Naive Bayes Multinomial con las mismas matrices.
6. **Evaluación:** accuracy, precisión, recall, F1 (macro), matrices de confusión, análisis de errores y validación cruzada de 5 particiones (con `Pipeline`, para que el TF-IDF se ajuste dentro de cada partición).
7. **Exportación** de `modelo.pkl`, `vectorizador.pkl` y `respuestas.json` con `joblib` / `json`.

### Comparativa de algoritmos (conjunto de prueba, 130 preguntas)

| Métrica | Regresión Logística | Naive Bayes |
|---|---|---|
| Accuracy | 0.854 | 0.808 |
| Precisión (macro) | 0.868 | 0.828 |
| Recall (macro) | 0.854 | 0.808 |
| **F1-score (macro)** | **0.851** | 0.804 |
| F1 macro, validación cruzada (5 folds) | **0.819 ± 0.037** | 0.773 ± 0.033 |

**Modelo seleccionado:** Regresión Logística.

**Justificación:** obtiene el mejor F1 macro tanto en el conjunto de prueba como en la validación cruzada; funciona mejor con el *fallback* (con umbral de 0.30 maneja bien 20 de 24 preguntas fuera de tema, contra 12 de 24 de Naive Bayes); y es un modelo lineal fácil de explicar, en el que cada fragmento de texto tiene un peso a favor o en contra de cada intención.

La intención más difícil es `fuera_de_alcance` (recall de 0.50), porque junta temas muy distintos. También hay confusiones entre intenciones parecidas, como *convocatorias* y *trámites*. Con la primera versión del dataset (423 preguntas, 12 intenciones) el F1 era de 0.784 en prueba y 0.833 en validación cruzada, pero no se compara directamente porque cambiaron las preguntas de prueba y el número de clases. Las matrices de confusión y el análisis completo están en `entrenamiento.ipynb`.

---

## Lógica de fallback

`app.py` solo carga el modelo, el vectorizador y las respuestas; recibe el mensaje del usuario, lo limpia igual que en el entrenamiento y predice la intención con `predict_proba`.

- Si la probabilidad más alta es **mayor o igual al umbral** (fijo en `0.30`), muestra la respuesta oficial de esa intención y su fuente.
- Si es **menor al umbral**, muestra un mensaje de *fallback* que pide reformular la pregunta y sugiere consultar upq.mx.

Si el modelo reconoce la pregunta como `fuera_de_alcance`, la app avisa que no tiene información oficial sobre ese tema. No necesita código extra, porque funciona como cualquier otra intención.

Con el umbral de `0.30` y preguntas que no se usaron para entrenar (el detalle está en el notebook):

| Prueba | Resultado |
|---|---|
| Preguntas de prueba aceptadas | 78 % |
| Preguntas de control de la UPQ bien respondidas | 34 de 36 |
| Fuera de tema, temas parecidos a los del dataset | 15 de 16 bien manejadas |
| Fuera de tema, temas nuevos | 5 de 8 bien manejadas |

Una pregunta fuera de tema está bien manejada si cae en el *fallback* o en `fuera_de_alcance`. Son pocas preguntas y no vienen de usuarios reales; las de control y las de temas parecidos también se usaron para decidir si agregar esa intención. **Limitación:** con temas totalmente nuevos, el chatbot todavía puede dar una respuesta que no corresponde.

---

## Requisitos

- Python **3.11** o superior
- pip
- Git

---

## Instalación paso a paso

### 1. Clonar el repositorio

```bash
git clone https://github.com/luisssarias/ChatBot_UPQ.git
cd ChatBot_UPQ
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

> `modelo.pkl`, `vectorizador.pkl` y `respuestas.json` ya vienen incluidos. Este paso solo es necesario para reentrenar o si se modifica `dataset.csv`.

**Opción A: Jupyter (para ver todo el proceso)**

```bash
jupyter notebook entrenamiento.ipynb
```

Ejecuta todas las celdas en orden (*Kernel → Restart & Run All*). Al terminar se regeneran los archivos `.pkl` y `respuestas.json`.

**Opción B: desde la terminal**

```bash
jupyter nbconvert --to notebook --execute --inplace entrenamiento.ipynb
```

---

## Levantar la interfaz

Con el entorno virtual activado, desde la raíz del proyecto:

```bash
streamlit run app.py
```

Se abre en el navegador en `http://localhost:8501`. Ejemplos de preguntas:

- "¿Qué carreras hay en la UPQ?"
- "¿Cuánto dura la ingeniería?"
- "¿Tienen bolsa de trabajo?"
- "¿Cuál es la capital de Francia?" → debe responder con el *fallback*.

Para detener el servidor: `Ctrl + C` en la terminal.

---

## Solución de problemas

| Problema | Solución |
|---|---|
| `FileNotFoundError: modelo.pkl` | Ejecuta `streamlit run app.py` desde la raíz del repo o vuelve a correr el notebook. |
| PowerShell no deja activar el entorno | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
| Error o advertencia de versión al cargar los `.pkl` | Instala las versiones exactas con `pip install -r requirements.txt` o reentrena con el notebook. |
| `pip` falla al descargar un paquete | Revisa tu conexión y vuelve a ejecutar `pip install -r requirements.txt`. |
| `streamlit: command not found` | Verifica que el entorno virtual esté activado o usa `python -m streamlit run app.py`. |

---

## Tecnologías

Python · pandas · numpy · scikit-learn · joblib · matplotlib · Streamlit · Jupyter

---

## Fuente de la información

Las respuestas del corpus se basan en información pública y oficial de la Universidad Politécnica de Querétaro ([upq.mx](https://upq.mx)). El logotipo se tomó de [upq.mx](https://upq.mx/storage/img/logo.svg) y se usa sin modificarlo. Este proyecto es académico y no es un canal oficial de la universidad.
