"""
app_cliente.py · Glaucoma-Detector cliente
--------------------------------------------
Una app de Streamlit que NO carga el modelo: le envía la imagen ocular a la API (api.py)
por HTTP y muestra lo que la API responde. Es la arquitectura "frontend + servicio":

    Navegador → app_cliente.py (Streamlit) → HTTP POST /predecir → api.py (FastAPI + modelo) → JSON

Variable de entorno (Render → Environment)
  API_URL   dirección de tu API, por ejemplo https://glaucoma-detector-api-xxxx.onrender.com  (sin "/" al final)

Prototipo educativo: NO es un dispositivo médico ni un diagnóstico.
"""

import os
import time

import altair as alt
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="Glaucoma-Detector · Cliente", page_icon="static/favicon.png", layout="wide")

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
ESPERA = 90  # segundos. En el plan gratuito, una API dormida tarda hasta ~1 minuto en despertar.

FONDO, PANEL, BORDE = "#F8FAFC", "#FFFFFF", "#E2E8F0"                      # fondo, tarjetas y bordes claros
TINTA, TENUE = "#0F172A", "#475569"                                           # texto principal y secundario
VISOR_CLARO, LAPIZ, ACERO, LADRILLO = "#EFF6FF", "#D97706", "#CBD5E1", "#DC2626"  # visor, acento, barras, alerta
AZUL = "#0284C7"                                                              # acento clínico principal
UMBRAL_DUDA = 0.60

st.markdown(f"""
<style>
/* ---- paleta clara (solo esta app; .streamlit/config.toml queda intacto para app.py) ---- */
.stApp {{background: {FONDO}; color: {TINTA};}}
[data-testid="stHeader"] {{background: transparent;}}
.stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3,
.stApp [data-testid="stWidgetLabel"] p, .stApp small {{color: {TINTA};}}
[data-testid="stSidebar"] {{background: {PANEL}; border-right: 1px solid {BORDE};}}
[data-testid="stSidebar"] a {{color: {AZUL};}}
.stApp [data-testid="stBaseButton-secondary"] {{background: {PANEL}; color: {TINTA}; border: 1px solid {BORDE}; border-radius: 8px;}}
.stApp [data-testid="stBaseButton-secondary"]:hover {{border-color: {AZUL}; color: {AZUL};}}
[data-testid="stFileUploaderDropzone"] {{background: {PANEL}; border: 1px dashed #93C5FD; border-radius: 12px;}}
[data-testid="stFileUploaderDropzone"] span, [data-testid="stFileUploaderDropzone"] small {{color: {TENUE};}}
[data-testid="stAlertContainer"] {{background: {PANEL}; border: 1px solid {BORDE}; border-left: 4px solid {AZUL}; border-radius: 10px;}}
[data-testid="stAlertContainer"] p {{color: {TINTA};}}
[data-testid="stMetric"] {{background: {PANEL}; border: 1px solid {BORDE}; border-radius: 12px; padding: .6rem .75rem;}}
[data-testid="stMetricLabel"] p {{color: {TENUE}; font-size: .8rem;}}
[data-testid="stMetricValue"] {{color: {AZUL}; font-size: 1.7rem;}}
[data-testid="stExpander"] details {{background: {PANEL}; border: 1px solid {BORDE}; border-radius: 12px;}}
[data-testid="stFileChip"] {{background: {FONDO}; border: 1px solid {BORDE}; color: {TINTA};}}
[data-testid="stFileChip"] * {{color: {TINTA};}}

/* ---- piezas propias de Glaucoma-Detector cliente ---- */
.block-container {{max-width: 1180px; padding-top: 2.2rem;}}
.cabecera {{background: {PANEL}; border: 1px solid {BORDE}; border-radius: 12px; padding: 1.35rem 1.6rem;}}
.cabecera h1 {{font-size: 2.5rem; font-weight: 700; margin: 0 0 .25rem 0; padding: 0; letter-spacing: -.01em; color: {TINTA};}}
.cabecera h1 .acento {{color: {AZUL};}}
.cabecera p {{font-size: 1.05rem; max-width: 64ch; color: {TENUE}; margin: 0;}}
.cabecera p strong {{color: {TINTA};}}
[class*="st-key-visor"] {{background: {VISOR_CLARO}; border: 1px solid #BFDBFE; border-radius: 12px; padding: 1.1rem;
    display: flex; justify-content: center;}}
[class*="st-key-visor"] img {{border-radius: 6px;}}
[class*="st-key-visor"] [data-testid="stCaptionContainer"] p {{color: {TENUE};}}
[data-testid="stMarkdownContainer"] p.lectura-version {{color: {TENUE}; margin: 0; text-transform: uppercase; letter-spacing: .08em; font-size: .8rem;}}
[data-testid="stMarkdownContainer"] p.lectura-clase {{font-size: 2.35rem; font-weight: 700; line-height: 1.1; margin: .15rem 0 .5rem 0;
    color: {TINTA}; border-bottom: 4px solid {LAPIZ}; display: inline-block; padding-bottom: .12rem;}}
[data-testid="stMarkdownContainer"] p.lectura-dato {{margin: 0 0 .2rem 0; color: {TINTA};}}
[data-testid="stMarkdownContainer"] p.duda {{color: {LADRILLO}; font-weight: 700; margin-top: .35rem;}}
[data-testid="stMarkdownContainer"] p.url-api {{font-family: ui-monospace, Menlo, monospace; font-size: .85rem; word-break: break-all;
    background: {FONDO}; color: {AZUL}; border: 1px solid {BORDE}; border-radius: 8px; padding: .5rem .7rem; margin: 0;}}
.flujo {{font-family: ui-monospace, Menlo, monospace; font-size: .85rem; background: {FONDO}; border: 1px solid {BORDE};
    border-radius: 8px; padding: .6rem .8rem; color: {TENUE}; line-height: 1.6;}}
</style>
""", unsafe_allow_html=True)


def pct(v):
    return f"{v * 100:.0f} %".replace(".", ",")


@st.cache_data(ttl=60, show_spinner=False)
def consultar(ruta: str):
    """GET a la API. Devuelve (datos, error)."""
    try:
        r = requests.get(f"{API_URL}{ruta}", timeout=ESPERA)
        r.raise_for_status()
        return r.json(), None
    except requests.exceptions.RequestException as e:
        return None, str(e)


def grafico(probabilidades: dict, clase: str):
    df = pd.DataFrame({"Clase": list(probabilidades), "p": list(probabilidades.values())})
    df["texto"] = df["p"].map(pct)
    df["leida"] = df["Clase"] == clase
    base = alt.Chart(df).encode(y=alt.Y("Clase:N", sort="-x", title=None, axis=alt.Axis(ticks=False, domain=False)))
    barras = base.mark_bar(height=14, cornerRadiusEnd=3).encode(
        x=alt.X("p:Q", scale=alt.Scale(domain=[0, 1]), axis=None),
        color=alt.condition("datum.leida", alt.value(LAPIZ), alt.value(ACERO)))
    texto = base.mark_text(align="left", dx=6, fontSize=13, color=TINTA).encode(x="p:Q", text="texto:N")
    return ((barras + texto).properties(height=150, background=PANEL)
            .configure_view(stroke=None, fill=PANEL)
            .configure_axis(labelFontSize=13, labelColor=TENUE, gridColor=BORDE))


# --------------------------------------------------------------------------- modo técnico
# Apagado: la app muestra solo lo que necesita quien la usa.
# Encendido: aparecen la URL de la API, el flujo, la versión del modelo, los tiempos y el JSON (para la clase).
# También se puede abrir encendido con ?tecnico=1 al final de la URL de la app.
with st.sidebar:
    tecnico = st.toggle("Modo técnico", value=st.query_params.get("tecnico") == "1",
                        help="Muestra cómo la app habla con la API: URL, versión del modelo, tiempos y respuesta JSON.")

# --------------------------------------------------------------------------- cabecera
if tecnico:
    titulo = 'Glaucoma-<span class="acento">Detector</span> · cliente'
    intro = ("Esta app no carga el modelo: envía tu imagen ocular a un <strong>servicio de inferencia</strong> "
             "y muestra lo que responde.")
else:
    titulo = 'Glaucoma-<span class="acento">Detector</span>'
    intro = "Sube una imagen ocular y el modelo te muestra qué patrón reconoce y con cuánta confianza."
st.markdown(f"""
<div class="cabecera">
  <h1>{titulo}</h1>
  <p>{intro} <strong>Es un prototipo educativo: no es un dispositivo médico ni sirve para diagnosticar.</strong></p>
</div>
""", unsafe_allow_html=True)
st.write("")

# --------------------------------------------------------------------------- barra lateral: estado de la API
with st.sidebar:
    if tecnico:
        st.subheader("Servicio de inferencia")
        st.markdown(f'<p class="url-api">{API_URL}</p>', unsafe_allow_html=True)
    with st.spinner("Conectando… la primera vez puede tardar hasta un minuto."):
        salud, error = consultar("/salud")
    if error:
        if tecnico:
            st.error("No hay conexión con la API.")
            st.caption(f"Detalle: {error}")
            st.markdown("Revisa que la variable de entorno **API_URL** tenga la dirección de tu API "
                        "y que el servicio esté activo en Render.")
        else:
            st.error("El servicio no está disponible en este momento. Intenta de nuevo en un minuto.")
        if st.button("Reintentar"):
            st.cache_data.clear()
            st.rerun()
        st.stop()
    datos_versiones, _ = consultar("/versiones")
    opciones = [v["version"] for v in (datos_versiones or {}).get("versiones", [])] or ["v1"]
    por_defecto = (datos_versiones or {}).get("por_defecto") or opciones[0]
    version = por_defecto if por_defecto in opciones else opciones[0]
    if tecnico:
        st.success("API conectada")
        version = st.radio("Versión del modelo", opciones, index=opciones.index(version),
                           format_func=lambda v: f"{v} (por defecto)" if v == por_defecto else v)
        st.markdown(f"[Abrir la documentación de la API]({API_URL}/docs)")
        st.markdown(f'<div class="flujo">Tú → esta app<br>→ POST {API_URL.split("//")[-1]}/predecir<br>'
                    f'→ modelo {version}<br>→ JSON → esta app</div>', unsafe_allow_html=True)
    else:
        st.success("Servicio listo")

# --------------------------------------------------------------------------- lectura
archivo = st.file_uploader("Imagen ocular (PNG, JPG, BMP o WEBP)", type=["png", "jpg", "jpeg", "bmp", "webp"])
if archivo is None:
    st.info("Sube una imagen para enviarla a la API." if tecnico else "Sube una imagen para analizarla.")
    st.stop()

izq, der = st.columns([5, 4], gap="large")
with izq:
    with st.container(key="visor"):
        st.image(archivo, caption=archivo.name, width="stretch")

with der:
    t0 = time.perf_counter()
    with st.spinner("Enviando la imagen a la API…" if tecnico else "Analizando la imagen…"):
        try:
            respuesta = requests.post(f"{API_URL}/predecir", params={"version": version},
                                      files={"archivo": (archivo.name, archivo.getvalue(), archivo.type)},
                                      timeout=ESPERA)
        except requests.exceptions.Timeout:
            st.error(f"La API no respondió en {ESPERA} segundos. Intenta de nuevo: quizá se estaba despertando."
                     if tecnico else "El servicio tardó demasiado en responder. Intenta de nuevo.")
            st.stop()
        except requests.exceptions.RequestException as e:
            st.error(f"No se pudo hablar con la API: {e}" if tecnico else "No se pudo analizar la imagen. Intenta de nuevo.")
            st.stop()
    ida_y_vuelta = (time.perf_counter() - t0) * 1000

    if respuesta.status_code != 200:
        detalle = respuesta.json().get("detail") if "json" in respuesta.headers.get("content-type", "") else respuesta.text
        st.error(f"La API respondió con el código {respuesta.status_code}: {detalle}" if tecnico
                 else f"No se pudo analizar la imagen: {detalle}" if respuesta.status_code < 500
                 else "El servicio tuvo un problema al analizar la imagen. Intenta de nuevo más tarde.")
        st.stop()

    r = respuesta.json()
    encabezado = f"La API leyó con la versión {r['version']}" if tecnico else "Resultado"
    st.markdown(f'<p class="lectura-version">{encabezado}</p>'
                f'<p class="lectura-clase">{r["clase"]}</p>'
                f'<p class="lectura-dato">Confianza: {pct(r["confianza"])}</p>', unsafe_allow_html=True)
    if r["confianza"] < UMBRAL_DUDA:
        st.markdown(f'<p class="duda">Confianza menor a {pct(UMBRAL_DUDA)}: el modelo duda.</p>', unsafe_allow_html=True)
    st.altair_chart(grafico(r["probabilidades"], r["clase"]), theme=None, width="stretch")

    if tecnico:
        c1, c2, c3 = st.columns(3)
        c1.metric("Código HTTP", respuesta.status_code)
        c2.metric("Modelo", f"{r['tiempo_ms']:.0f} ms")
        c3.metric("Ida y vuelta", f"{ida_y_vuelta:.0f} ms", help="Lo que tardó todo: subir la imagen por internet, "
                  "que la API la lea y que vuelva la respuesta. La diferencia con el tiempo del modelo es la red.")
        with st.expander("Respuesta de la API en JSON"):
            st.json(r)