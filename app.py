"""
Chatbot UPQ - interfaz de chat en Streamlit.

Este script NO entrena el modelo. Solo:
1. Carga el modelo y el vectorizador generados por entrenamiento.ipynb.
2. Recibe la pregunta del usuario.
3. Predice la intención y su confianza.
4. Devuelve la respuesta oficial o un mensaje de fallback si la confianza es baja.
"""

import json
import re
import unicodedata

import joblib
import streamlit as st

# Umbral de confianza por defecto (se puede mover desde la barra lateral)
UMBRAL_POR_DEFECTO = 0.30

MENSAJE_FALLBACK = (
    "No estoy seguro de haber entendido tu pregunta. ¿Puedes reformularla? "
    "Puedo ayudarte con carreras, posgrados, ubicación, contacto, plan de estudios, "
    "estadías, trámites, convocatorias, vinculación, valores e historia de la UPQ. "
    "También puedes consultar https://upq.mx o llamar al 442 101 9000."
)


def limpiar_texto(texto):
    """Misma limpieza que se usó en el notebook de entrenamiento."""
    texto = str(texto).lower()
    texto = texto.replace("ñ", "__enie__")
    texto = unicodedata.normalize("NFD", texto)
    texto = "".join(ch for ch in texto if unicodedata.category(ch) != "Mn")
    texto = texto.replace("__enie__", "ñ")
    texto = re.sub(r"[^a-zñ\s]", " ", texto)
    texto = re.sub(r"\s+", " ", texto).strip()
    return texto


@st.cache_resource
def cargar_archivos():
    modelo = joblib.load("modelo.pkl")
    vectorizador = joblib.load("vectorizador.pkl")
    with open("respuestas.json", encoding="utf-8") as f:
        respuestas = json.load(f)
    return modelo, vectorizador, respuestas


def predecir(pregunta, modelo, vectorizador):
    """Regresa (intención, confianza). Si el texto queda vacío, la confianza es 0."""
    texto = limpiar_texto(pregunta)
    if not texto:
        return None, 0.0
    vector = vectorizador.transform([texto])
    probabilidades = modelo.predict_proba(vector)[0]
    i = probabilidades.argmax()
    return modelo.classes_[i], float(probabilidades[i])


def generar_respuesta(pregunta, umbral, modelo, vectorizador, respuestas):
    intencion, confianza = predecir(pregunta, modelo, vectorizador)
    if intencion is None or confianza < umbral:
        return MENSAJE_FALLBACK, intencion, confianza, False
    datos = respuestas[intencion]
    texto = f"{datos['respuesta']}\n\nFuente: {datos['fuente_url']}"
    return texto, intencion, confianza, True


# ---------------- Interfaz ----------------
st.set_page_config(page_title="Chatbot UPQ", page_icon="🎓")
st.title("🎓 Chatbot UPQ")
st.caption("Preguntas frecuentes sobre la Universidad Politécnica de Querétaro. "
           "Proyecto académico, no es un canal oficial de la universidad.")

modelo, vectorizador, respuestas = cargar_archivos()

with st.sidebar:
    st.header("Configuración")
    umbral = st.slider("Umbral de confianza", 0.0, 1.0, UMBRAL_POR_DEFECTO, 0.05,
                       help="Si la confianza del modelo es menor a este valor, se muestra el mensaje de fallback.")
    mostrar_detalle = st.checkbox("Mostrar intención y confianza", value=True)
    if st.button("Borrar conversación"):
        st.session_state.mensajes = []

# Historial del chat
if "mensajes" not in st.session_state:
    st.session_state.mensajes = []

for m in st.session_state.mensajes:
    with st.chat_message(m["rol"]):
        st.markdown(m["texto"])
        if m.get("detalle") and mostrar_detalle:
            st.caption(m["detalle"])

pregunta = st.chat_input("Escribe tu pregunta sobre la UPQ...")
if pregunta:
    st.session_state.mensajes.append({"rol": "user", "texto": pregunta})
    with st.chat_message("user"):
        st.markdown(pregunta)

    texto, intencion, confianza, reconocida = generar_respuesta(
        pregunta, umbral, modelo, vectorizador, respuestas
    )
    estado = "respuesta" if reconocida else "fallback"
    detalle = f"Intención: {intencion or 'ninguna'} · Confianza: {confianza:.3f} · Umbral usado: {umbral:.2f} · ({estado})"

    st.session_state.mensajes.append({"rol": "assistant", "texto": texto, "detalle": detalle})
    with st.chat_message("assistant"):
        st.markdown(texto)
        if mostrar_detalle:
            st.caption(detalle)
