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

Archivo: `dataset.csv` — **13 intenciones**, **747 preguntas**, todas relacionadas con la UPQ, además de los saludos. Hay 12 intenciones con 60 variantes cada una y una (`fuera_de_alcance`, con 27) para temas de la UPQ que el chatbot no cubre, como costos o biblioteca. Se incluyen sinónimos, palabras sueltas y frases informales. No hay ejemplos de temas ajenos a la UPQ.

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

La duración, los periodos y las estadías se revisaron en las páginas de las 7 carreras y son iguales en todas; en `fuente_url` se dejó la de Ingeniería en Datos e Inteligencia Artificial como ejemplo. La respuesta de `fuera_de_alcance` no da información sobre el tema: pide reformular la pregunta y da el contacto oficial.

---

## Pipeline del modelo

1. **Carga del CSV** con pandas y revisión (nulos, duplicados, balance de clases).
2. **Limpieza del texto:** minúsculas, eliminación de acentos (se conserva la ñ), signos de puntuación, números y espacios extra. No se quitan *stopwords* porque palabras como "dónde" o "cuánto" ayudan a identificar la intención.
3. **División train/test** estratificada: 75 % / 25 % (`random_state=42`).
4. **Vectorización TF-IDF** con n-gramas de caracteres de 3 a 5 (`analyzer="char_wb"`), ajustada **solo con el conjunto de entrenamiento** (sin fuga de información).
5. **Entrenamiento** de Regresión Logística y Naive Bayes Multinomial con las mismas matrices.
6. **Evaluación:** accuracy, precisión, recall, F1 (macro), matrices de confusión, análisis de errores y validación cruzada de 5 particiones (con `Pipeline`, para que el TF-IDF se ajuste dentro de cada partición).
7. **Exportación** de `modelo.pkl`, `vectorizador.pkl` y `respuestas.json` con `joblib` / `json`.

### Comparativa de algoritmos (conjunto de prueba, 187 preguntas)

| Métrica | Regresión Logística | Naive Bayes |
|---|---|---|
| Accuracy | 0.909 | 0.882 |
| Precisión (macro) | 0.920 | 0.899 |
| Recall (macro) | 0.884 | 0.852 |
| **F1-score (macro)** | **0.884** | 0.847 |
| F1 macro, validación cruzada (5 folds) | **0.877 ± 0.016** | 0.844 ± 0.023 |

**Modelo seleccionado:** Regresión Logística.

**Justificación:** obtiene el mejor F1 macro tanto en el conjunto de prueba como en la validación cruzada; funciona mejor con el *fallback* (con umbral de 0.60 rechaza 53 de 63 preguntas ajenas, contra 29 de Naive Bayes, aunque Naive Bayes responde bien más preguntas de la UPQ: 101 de 108 contra 93); y es un modelo lineal fácil de explicar, en el que cada fragmento de texto tiene un peso a favor o en contra de cada intención.

La intención más difícil de reconocer es `fuera_de_alcance` (recall de 0.29), porque tiene pocos ejemplos y comparte palabras con otras. Las métricas de versiones anteriores del dataset no se comparan directamente, porque cambiaron las preguntas. Las matrices de confusión y el análisis completo están en `entrenamiento.ipynb`.

---

## Lógica de fallback

`app.py` solo carga el modelo, el vectorizador y las respuestas; recibe el mensaje del usuario, lo limpia igual que en el entrenamiento y predice la intención con `predict_proba`.

Muestra un mensaje de *fallback*, que pide reformular la pregunta y sugiere consultar upq.mx, en tres casos:

1. El texto queda vacío después de limpiarlo.
2. La probabilidad más alta es **menor al umbral**, que está fijo en `0.60`.
3. La intención es `fuera_de_alcance`: es un tema de la UPQ, pero no tenemos esa información (por ejemplo, costos).

En los demás casos, muestra la respuesta de la intención y su fuente.

El umbral se eligió en el notebook con preguntas que no están en el dataset ni se usan para entrenar:

| Umbral | UPQ bien respondidas | Ajenas rechazadas |
|---|---|---|
| 0.30 | 106 de 108 | 30 de 63 |
| 0.50 | 101 de 108 | 43 de 63 |
| **0.60** | **93 de 108** | **53 de 63** |
| 0.65 | 88 de 108 | 54 de 63 |

Estas preguntas se usaron para comparar opciones y elegir el umbral, así que no son una prueba independiente. Tampoco vienen de usuarios reales.

**Limitaciones:** un umbral más alto rechaza más temas ajenos, pero también más preguntas válidas. En las preguntas de la UPQ del conjunto de prueba (sin contar `fuera_de_alcance`), las bien respondidas bajan del 91 % con 0.30 al 76 % con 0.60. Además, el modelo siempre elige una de las intenciones que conoce, por lo que algunas preguntas ajenas todavía pasan. Por ejemplo, "¿cuándo inicia la champions?" llega a 0.612 porque se parece a las preguntas de `convocatorias`.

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
