"""
Chatbot UPQ - interfaz de chat en Streamlit.

Este script NO entrena el modelo. Solo:
1. Carga el modelo y el vectorizador generados por entrenamiento.ipynb.
2. Recibe la pregunta del usuario.
3. Predice la intención y su confianza.
4. Devuelve la respuesta oficial o un mensaje de fallback si no reconoce la pregunta.
"""

import json
import re
import unicodedata

import joblib
import streamlit as st

# Umbral de confianza para el fallback (se eligió en el notebook)
UMBRAL = 0.60

# Logotipo oficial de la UPQ (tomado de upq.mx, sin modificar)
LOGO = "logo_upq.svg"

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
    # También se pide reformular si es un tema de la UPQ que no cubrimos (por ejemplo, costos)
    if intencion is None or confianza < umbral or intencion == "fuera_de_alcance":
        return MENSAJE_FALLBACK, intencion, confianza, False
    datos = respuestas[intencion]
    texto = f"{datos['respuesta']}\n\nFuente: {datos['fuente_url']}"
    return texto, intencion, confianza, True


# ---------------- Interfaz ----------------
st.set_page_config(page_title="Chatbot UPQ", page_icon=LOGO)

# Estilos sencillos: encabezado, preguntas a la derecha y respuestas a la izquierda
st.markdown("""
<style>
.block-container { max-width: 760px; padding-top: 3rem; }
.st-key-encabezado { border-bottom: 2px solid #A31F34; padding-bottom: 0.75rem; }
.st-key-encabezado h1 { font-size: 1.75rem; padding: 0; }
[data-testid="stChatMessage"] { padding: 0.75rem 1rem; border-radius: 8px; background: #F5F6F8; }
[data-testid^="stChatMessageAvatar"] { display: none; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    background: #18162E; width: fit-content; max-width: 85%; margin-left: auto;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) p { color: #FFFFFF; }
</style>
""", unsafe_allow_html=True)

with st.container(key="encabezado", horizontal=True, vertical_alignment="center"):
    st.image(LOGO, width=72)
    st.title("Chatbot UPQ", anchor=False, width="content")

st.caption("Preguntas frecuentes sobre la Universidad Politécnica de Querétaro. "
           "Proyecto académico, no es un canal oficial de la universidad.")

modelo, vectorizador, respuestas = cargar_archivos()

if st.button("Borrar conversación"):
    st.session_state.mensajes = []

# Historial del chat
if "mensajes" not in st.session_state:
    st.session_state.mensajes = []

for m in st.session_state.mensajes:
    with st.chat_message(m["rol"]):
        st.markdown(m["texto"])
        if m.get("detalle"):
            st.caption(m["detalle"])

pregunta = st.chat_input("Escribe tu pregunta sobre la UPQ...")
if pregunta:
    st.session_state.mensajes.append({"rol": "user", "texto": pregunta})
    with st.chat_message("user"):
        st.markdown(pregunta)

    texto, intencion, confianza, reconocida = generar_respuesta(
        pregunta, UMBRAL, modelo, vectorizador, respuestas
    )
    estado = "respuesta" if reconocida else "fallback"
    detalle = f"Intención: {intencion or 'ninguna'} · Confianza: {confianza:.3f} · Umbral usado: {UMBRAL:.2f} · ({estado})"

    st.session_state.mensajes.append({"rol": "assistant", "texto": texto, "detalle": detalle})
    with st.chat_message("assistant"):
        st.markdown(texto)
        st.caption(detalle)
