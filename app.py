"""
Glaucoma-Detector · app de Streamlit para analizar imágenes oculares con distintas versiones
de un clasificador y comparar su desempeño.

Prototipo educativo: no es un dispositivo médico ni sirve para diagnosticar.
"""

import io
import json
import os
import tempfile
import zipfile

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError

import glaucoma_detector_core as gdc

st.set_page_config(page_title="Glaucoma-Detector", page_icon="static/favicon.png", layout="wide")

# --------------------------------------------------------------------------- estilo (paleta clara)
FONDO = "#F8FAFC"          # blanco humo suave para el fondo general
SUPERFICIE = "#FFFFFF"     # tarjetas y paneles blancos
BORDE = "#E2E8F0"          # bordes sutiles
TINTA = "#0F172A"          # texto principal oscuro de alto contraste
TEXTO_SUAVE = "#475569"    # etiquetas, descripciones y notas
VISOR_CLARO = "#EFF6FF"    # fondo claro del visor de imagen
LAPIZ = "#D97706"          # ámbar para resaltar la clase predicha
ACERO = "#CBD5E1"          # barra neutral para el resto de clases
AZUL = "#0284C7"           # acento clínico principal
TEAL = "#0D9488"           # acento secundario
LADRILLO = "#DC2626"       # aviso de baja confianza / duda
FUENTE = "Atkinson Hyperlegible"
COLORES_VERSION = [AZUL, TEAL, "#64748B", "#0369A1"]
UMBRAL_DUDA = 0.60
DIR_APP = os.path.dirname(os.path.abspath(__file__))

st.markdown(f"""
<style>
.stApp {{background-color: {FONDO}; color: {TINTA};}}
.block-container {{max-width: 1180px; padding-top: 2.2rem;}}
h1, h2, h3, h4 {{color: {TINTA}; letter-spacing: -0.01em;}}
.cabecera {{background: {SUPERFICIE}; border: 1px solid {BORDE}; border-radius: 10px;
    padding: 1.4rem 1.6rem; margin-bottom: 1.25rem;}}
.cabecera h1 {{font-size: 2.5rem; font-weight: 700; margin: 0 0 .3rem 0; padding: 0; color: {TINTA};}}
.cabecera p {{font-size: 1.05rem; max-width: 66ch; color: {TEXTO_SUAVE}; margin: 0;}}
.cabecera p strong {{color: {TINTA};}}
[class*="st-key-visor"] {{background: {VISOR_CLARO}; border: 1px solid #BFDBFE; border-radius: 8px;
    padding: 1.1rem; min-height: 22rem; display: flex; justify-content: center;}}
[class*="st-key-visor"] img {{border-radius: 4px;}}
[class*="st-key-visor"] [data-testid="stCaptionContainer"] {{color: {TEXTO_SUAVE};}}
[data-testid="stMarkdownContainer"] p.visor-vacio {{color: {TEXTO_SUAVE}; font-size: 1.05rem;
    max-width: 36ch; margin: 7rem auto; text-align: center;}}
[data-testid="stMarkdownContainer"] p.lectura-version {{color: {TEXTO_SUAVE}; margin: 0; font-size: .95rem;}}
[data-testid="stMarkdownContainer"] p.lectura-clase {{font-size: 2.35rem; font-weight: 700; line-height: 1.1;
    margin: .15rem 0 .5rem 0; color: {TINTA}; border-bottom: 4px solid {LAPIZ}; display: inline-block;
    padding-bottom: .12rem;}}
[data-testid="stMarkdownContainer"] p.lectura-dato {{margin: 0 0 .2rem 0; color: {TINTA};}}
[data-testid="stMarkdownContainer"] p.duda {{color: {LADRILLO}; font-weight: 700; margin-top: .4rem;}}
dl.ficha {{display: grid; grid-template-columns: 1fr auto; gap: .35rem .75rem; margin: .75rem 0 1rem 0;
    font-size: .95rem; background: {SUPERFICIE}; border: 1px solid {BORDE}; border-radius: 8px;
    padding: .85rem 1rem;}}
dl.ficha dt {{color: {TEXTO_SUAVE}; font-weight: 400;}}
dl.ficha dd {{margin: 0; font-weight: 700; text-align: right; font-variant-numeric: tabular-nums; color: {TINTA};}}
[data-testid="stMarkdownContainer"] p.nota {{color: {TEXTO_SUAVE}; font-size: .95rem; max-width: 72ch;}}
</style>
""", unsafe_allow_html=True)


def pct(v, decimales=0):
    """0.725 → '72,5 %' (formato colombiano)."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    return f"{v * 100:.{decimales}f} %".replace(".", ",")


def coma(v, decimales=2):
    return "—" if v is None else f"{v:.{decimales}f}".replace(".", ",")


MESES = ["ene.", "feb.", "mar.", "abr.", "may.", "jun.", "jul.", "ago.", "sep.", "oct.", "nov.", "dic."]


def fecha(texto):
    """'2026-12-10T08:26:09' → '10 dic. 2026'."""
    try:
        a, mes, d = str(texto)[:10].split("-")
        return f"{int(d)} {MESES[int(mes) - 1]} {a}"
    except (ValueError, IndexError):
        return "—"


def tasa(v):
    """0.0001 → '0,0001'. Deja el texto si no es un número (p. ej. 'desconocido')."""
    if not isinstance(v, (int, float)):
        return str(v) if v is not None else "—"
    return f"{v:.6f}".rstrip("0").replace(".", ",")


def miles(v):
    return "desconocido" if v is None else f"{v:,}".replace(",", ".")


def leer_json(ruta):
    with open(ruta, encoding="utf-8") as f:
        return json.load(f)


def estilo_grafico(grafico):
    return (grafico.configure_axis(labelFont=FUENTE, titleFont=FUENTE, labelColor=TEXTO_SUAVE,
                                   titleColor=TEXTO_SUAVE, gridColor=BORDE, domainColor="#CBD5E1",
                                   tickColor="#CBD5E1", labelFontSize=13)
            .configure_legend(labelFont=FUENTE, titleFont=FUENTE, labelColor=TINTA, titleColor=TINTA,
                              labelFontSize=13)
            .configure_text(font=FUENTE, color=TINTA)
            .configure_view(stroke=None, fill=SUPERFICIE))


# --------------------------------------------------------------------------- modelos
@st.cache_resource(show_spinner="Cargando el modelo…")
def modelo_en_cache(ruta_h5: str, _firma: float):
    return gdc.cargar_modelo(ruta_h5)


def cargar_version(info: dict):
    """Devuelve (modelo, etiquetas). Lanza ValueError si la versión está incompleta."""
    h5 = os.path.join(info["ruta"], "keras_model.h5")
    modelo = modelo_en_cache(h5, os.path.getmtime(h5))
    with open(os.path.join(info["ruta"], "labels.txt"), encoding="utf-8") as f:
        etiquetas = gdc.leer_etiquetas(f.read())
    if int(modelo.output_shape[-1]) != len(etiquetas):
        raise ValueError(f"tiene {modelo.output_shape[-1]} salidas y labels.txt trae {len(etiquetas)} clases")
    return modelo, etiquetas


def abrir_subida(archivo):
    """Abre una imagen subida. Devuelve None si el archivo no es una imagen válida."""
    try:
        imagen = Image.open(archivo)
        imagen.load()
        return imagen
    except (UnidentifiedImageError, OSError):
        return None


def carpeta_de_sesion():
    """Cada sesión guarda su modelo propio aparte: en la nube varias personas usan la app a la vez."""
    if "carpeta_propia" not in st.session_state:
        st.session_state["carpeta_propia"] = tempfile.mkdtemp(prefix="glaucoma_detector_")
    return st.session_state["carpeta_propia"]


REGISTRO = gdc.descubrir_versiones(DIR_APP)
VERSIONES = REGISTRO["versiones"]
EN_USO = REGISTRO["recomendada"]

# --------------------------------------------------------------------------- cabecera
st.markdown("""
<div class="cabecera">
  <h1>Glaucoma-Detector</h1>
  <p>Analiza imágenes oculares con distintas versiones de un clasificador y compara su desempeño
  con las mismas imágenes de prueba. <strong>Es un prototipo educativo: no es un dispositivo médico
  ni sirve para diagnosticar.</strong> Usa solo imágenes públicas y sin datos de pacientes.</p>
</div>
""", unsafe_allow_html=True)

# --------------------------------------------------------------------------- barra lateral
with st.sidebar:
    st.subheader("Versión del modelo")
    opciones = list(VERSIONES)
    with st.expander("Usar mi propio modelo de Teachable Machine"):
        h5_subido = st.file_uploader("keras_model.h5", type=["h5"])
        labels_subido = st.file_uploader("labels.txt", type=["txt"])
        if h5_subido and labels_subido:
            carpeta = carpeta_de_sesion()
            for subido, nombre in ((h5_subido, "keras_model.h5"), (labels_subido, "labels.txt")):
                with open(os.path.join(carpeta, nombre), "wb") as f:
                    f.write(subido.getbuffer())
            VERSIONES["propio"] = {"version": "propio", "descripcion": "Tu modelo", "ruta": carpeta}
            opciones.append("propio")
    if not opciones:
        st.error("No hay modelos. Sube la carpeta models/ al repositorio o carga tu propio modelo arriba.")
        st.stop()

    version = st.radio(
        "Versión", opciones, index=opciones.index(EN_USO) if EN_USO in opciones else 0,
        format_func=lambda v: f"{v}: {VERSIONES[v].get('descripcion') or 'sin descripción'}",
        label_visibility="collapsed")
    info = VERSIONES[version]
    try:
        modelo, etiquetas = cargar_version(info)
    except ValueError as e:
        st.error(f"La versión {version} no se puede usar: {e}.")
        st.stop()

    m = (info.get("metricas") or {}).get("prueba") or {}
    m_limpia = (info.get("metricas") or {}).get("prueba_limpia") or {}
    filas = [("Exactitud", pct(m.get("accuracy"), 1)),
             ("F1 macro", coma(m.get("f1_macro"))),
             ("F1 sin copias", coma(m_limpia.get("f1_macro"))),
             ("Viene de", info.get("padre") or ("Teachable Machine" if version == "v1" else "—")),
             ("Entrenados", miles(info.get("parametros_entrenables"))),
             ("Fecha", fecha(info.get("fecha")))]
    st.markdown('<dl class="ficha">' + "".join(f"<dt>{a}</dt><dd>{b}</dd>" for a, b in filas) + "</dl>",
                unsafe_allow_html=True)
    if len(VERSIONES) == 1:
        st.markdown("Es la única versión disponible. Sube la carpeta `models/` con tus versiones para comparar.")
    elif version == EN_USO:
        st.markdown("Es la versión en uso: ninguna otra la supera con claridad.")
    hp = info.get("hiperparametros")
    if hp:
        with st.expander("Hiperparámetros"):
            st.dataframe(pd.DataFrame({"valor": {k: str(v) for k, v in hp.items()}}), width="stretch")

lectura, comparacion, evaluacion, servicio = st.tabs(
    ["Analizar imagen", "Comparar versiones", "Evaluar una carpeta", "Cómo responde el servicio"])


def grafico_probabilidades(probabilidades: dict, clase: str):
    df = pd.DataFrame({"Clase": list(probabilidades), "p": list(probabilidades.values())})
    df["texto"] = df["p"].map(pct)
    df["leida"] = df["Clase"] == clase
    base = alt.Chart(df).encode(y=alt.Y("Clase:N", sort="-x", title=None, axis=alt.Axis(ticks=False, domain=False)))
    barras = base.mark_bar(height=14, cornerRadiusEnd=3).encode(
        x=alt.X("p:Q", scale=alt.Scale(domain=[0, 1]), axis=None),
        color=alt.condition("datum.leida", alt.value(LAPIZ), alt.value(ACERO)),
        tooltip=[alt.Tooltip("Clase:N"), alt.Tooltip("texto:N", title="Probabilidad")])
    texto = base.mark_text(align="left", dx=6, fontSize=13, color=TINTA).encode(x="p:Q", text="texto:N")
    return estilo_grafico((barras + texto).properties(height=150))


# --------------------------------------------------------------------------- 1 · analizar
with lectura:
    archivos = st.file_uploader("Imágenes oculares (PNG, JPG, BMP o WEBP)", accept_multiple_files=True,
                                type=[e[1:] for e in gdc.EXTENSIONES])
    comparar = st.toggle("Analizar cada imagen también con las demás versiones")
    if not archivos:
        with st.container(key="visor_vacio"):
            st.markdown(f'<p class="visor-vacio">Sube una imagen ocular para analizarla con la versión '
                        f"{version}.</p>", unsafe_allow_html=True)
    for i, archivo in enumerate(archivos or []):
        imagen = abrir_subida(archivo)
        if imagen is None:
            st.error(f"{archivo.name} no se pudo abrir como imagen. Revisa que sea un PNG o JPG sin dañar.")
            continue
        try:
            r = gdc.inferir(modelo, etiquetas, imagen, version)
        except ValueError as e:
            st.error(f"{archivo.name}: {e}")
            continue
        izq, der = st.columns([5, 4], gap="large")
        with izq:
            with st.container(key=f"visor_{i}"):
                st.image(imagen, caption=archivo.name, width="stretch")
        with der:
            st.markdown(f'<p class="lectura-version">La versión {version} predice</p>'
                        f'<p class="lectura-clase">{r["clase"]}</p>'
                        f'<p class="lectura-dato">Confianza: {pct(r["confianza"])}</p>'
                        f'<p class="lectura-dato">Tiempo de respuesta: {r["tiempo_ms"]:.0f} ms</p>',
                        unsafe_allow_html=True)
            if r["confianza"] < UMBRAL_DUDA:
                st.markdown(f'<p class="duda">Confianza menor a {pct(UMBRAL_DUDA)}: el modelo duda. '
                            "No saques conclusiones de esta lectura.</p>", unsafe_allow_html=True)
            st.altair_chart(grafico_probabilidades(r["probabilidades"], r["clase"]), theme=None, width="stretch")
            with st.expander("Respuesta del servicio en JSON"):
                st.json({**r, "confianza": round(r["confianza"], 4),
                         "probabilidades": {k: round(v, 4) for k, v in r["probabilidades"].items()}})
        if comparar:
            filas = []
            for v, inf in VERSIONES.items():
                try:
                    mv, ev = cargar_version(inf)
                except ValueError as e:
                    st.caption(f"Se omitió {v}: {e}.")
                    continue
                rv = gdc.inferir(mv, ev, imagen, v)
                filas.append({"Versión": v, "Predice": rv["clase"], "Confianza": pct(rv["confianza"]),
                              **{e: pct(rv["probabilidades"][e]) for e in ev}})
            st.dataframe(pd.DataFrame(filas).set_index("Versión"), width="stretch")
        st.divider()

# --------------------------------------------------------------------------- 2 · comparar
with comparacion:
    con_metricas = {v: i for v, i in VERSIONES.items() if i.get("metricas")}
    if not con_metricas:
        st.markdown("Todavía no hay métricas. Agrega tus evaluaciones en la carpeta `models/` "
                    "para comparar versiones.")
    else:
        prueba = REGISTRO.get("prueba") or {}
        texto_prueba = f"Todas las versiones se midieron con las mismas {prueba.get('n', '')} imágenes de prueba."
        if prueba.get("contaminadas"):
            texto_prueba += (f" {prueba['contaminadas']} de ellas son copias de imágenes de entrenamiento; "
                             "la fila «F1 sin copias» las deja por fuera.")
        st.markdown(f'<p class="nota">{texto_prueba} La versión en uso solo se reemplaza si otra la supera por más '
                    "de una imagen sin empeorar en ninguna clase.</p>", unsafe_allow_html=True)

        filas = []
        for v, i in con_metricas.items():
            p = i["metricas"].get("prueba", {})
            l = i["metricas"].get("prueba_limpia", {})
            hp = i.get("hiperparametros") or {}
            filas.append({"Versión": v + (" (en uso)" if v == EN_USO else ""), "Viene de": i.get("padre") or "Teachable Machine",
                          "Exactitud": pct(p.get("accuracy"), 1), "Precisión": pct(p.get("precision_macro"), 1),
                          "Recall": pct(p.get("recall_macro"), 1), "F1 macro": coma(p.get("f1_macro")),
                          "F1 sin copias": coma(l.get("f1_macro")),
                          "Tasa": tasa(hp.get("tasa_aprendizaje")),
                          "Épocas": str(hp.get("epocas_reales", hp.get("epocas", "—"))),
                          "Lote": str(hp.get("tamano_lote", "—")),
                          "Parámetros entrenados": miles(i.get("parametros_entrenables")),
                          "Tiempo": f"{i['tiempo_entrenamiento_s']:.0f} s" if i.get("tiempo_entrenamiento_s") else "—"})
        st.dataframe(pd.DataFrame(filas).set_index("Versión"), width="stretch")

        nombres = {"accuracy": "Exactitud", "precision_macro": "Precisión", "recall_macro": "Recall",
                   "f1_macro": "F1 macro"}
        puntos = [{"Versión": v, "Métrica": n, "valor": i["metricas"]["prueba"][k],
                   "texto": pct(i["metricas"]["prueba"][k], 1)}
                  for v, i in con_metricas.items() for k, n in nombres.items()]
        puntos += [{"Versión": v, "Métrica": "F1 macro sin copias", "valor": i["metricas"]["prueba_limpia"]["f1_macro"],
                    "texto": pct(i["metricas"]["prueba_limpia"]["f1_macro"], 1)}
                   for v, i in con_metricas.items() if "prueba_limpia" in i["metricas"]]
        orden = [*nombres.values(), "F1 macro sin copias"]
        escala = alt.Scale(domain=list(con_metricas), range=COLORES_VERSION[:len(con_metricas)])
        base = alt.Chart(pd.DataFrame(puntos)).encode(
            y=alt.Y("Métrica:N", sort=orden, title=None, axis=alt.Axis(ticks=False, domain=False)))
        eje_x = alt.Scale(domain=[0.5, 0.8], zero=False, clamp=True)
        rango = base.mark_rule(color="#CBD5E1", strokeWidth=2).encode(
            x=alt.X("min(valor):Q", scale=eje_x), x2="max(valor):Q")
        circulos = base.mark_circle(size=170, opacity=1).encode(
            x=alt.X("valor:Q", scale=eje_x,
                    axis=alt.Axis(values=[.5, .55, .6, .65, .7, .75, .8], labelExpr="format(datum.value * 100, '.0f') + ' %'"),
                    title=None),
            color=alt.Color("Versión:N", scale=escala, legend=alt.Legend(orient="top", title=None)),
            tooltip=["Versión:N", "Métrica:N", alt.Tooltip("texto:N", title="Valor")])
        st.markdown("#### Cada punto es una versión")
        st.altair_chart(estilo_grafico((rango + circulos).properties(height=230)), theme=None, width="stretch")
        st.markdown('<p class="nota">El eje empieza en 50 % para que se vean las diferencias. Con 40 imágenes, '
                    "una imagen vale 2,5 puntos.</p>", unsafe_allow_html=True)

        st.markdown("#### De cada clase, ¿cuántos casos encontró?")
        recall = pd.DataFrame({v: {c: pct(d["recall"]) for c, d in (i.get("por_clase") or {}).items()}
                               for v, i in con_metricas.items()})
        recall.index.name = "Clase real"
        st.dataframe(recall, width="stretch")

        st.markdown("#### Matrices de confusión")
        st.markdown('<p class="nota">Filas: lo que era. Columnas: lo que dijo el modelo. La diagonal son los '
                    "aciertos.</p>", unsafe_allow_html=True)
        for col, (v, i) in zip(st.columns(len(con_metricas)), con_metricas.items()):
            matriz = i.get("matriz_prueba")
            if not matriz:
                continue
            cortos = [c.replace("Neumonía ", "N. ") for c in (i.get("clases") or etiquetas)]
            df = pd.DataFrame([{"Real": cortos[a], "Dijo": cortos[b], "n": matriz[a][b]}
                               for a in range(len(matriz)) for b in range(len(matriz))])
            base = alt.Chart(df).encode(x=alt.X("Dijo:N", sort=cortos, title=None, axis=alt.Axis(labelAngle=-30)),
                                        y=alt.Y("Real:N", sort=cortos, title=None))
            celdas = base.mark_rect(stroke=SUPERFICIE, strokeWidth=2).encode(
                color=alt.Color("n:Q", scale=alt.Scale(range=["#F1F5F9", AZUL]), legend=None))
            numeros = base.mark_text(fontSize=15).encode(
                text="n:Q", color=alt.condition("datum.n >= 6", alt.value("white"), alt.value(TINTA)))
            with col:
                st.markdown(f"**{v}**")
                st.altair_chart(estilo_grafico((celdas + numeros).properties(height=230)), theme=None,
                                width="stretch")

# --------------------------------------------------------------------------- 3 · evaluar
with evaluacion:
    st.markdown(f'<p class="nota">Sube un ZIP con una subcarpeta por clase, por ejemplo Prueba Data/glaucoma/. '
                f"La versión {version} lee cada imagen y se compara con la carpeta donde estaba.</p>",
                unsafe_allow_html=True)
    zip_subido = st.file_uploader("Carpeta de prueba en ZIP", type=["zip"])
    if zip_subido:
        with zipfile.ZipFile(io.BytesIO(zip_subido.getvalue())) as zf:
            nombres_zip = [n for n in zf.namelist()
                           if n.lower().endswith(gdc.EXTENSIONES) and not n.startswith("__MACOSX") and "/" in n]
            carpetas = sorted({n.rstrip("/").split("/")[-2] for n in nombres_zip})
            st.markdown("Revisa a qué clase corresponde cada carpeta:")
            mapa = {}
            for col, carpeta in zip(st.columns(max(1, len(carpetas))), carpetas):
                sugerida = gdc.nombre_limpio(carpeta)
                mapa[carpeta] = col.selectbox(carpeta, range(len(etiquetas)), format_func=lambda k: etiquetas[k],
                                              index=etiquetas.index(sugerida) if sugerida in etiquetas else 0,
                                              key=f"mapa_{carpeta}")
            if st.button("Evaluar la carpeta", type="primary"):
                reales, predichas, confianzas, archivos_ev, ilegibles = [], [], [], [], []
                barra = st.progress(0.0)
                for k, n in enumerate(nombres_zip):
                    imagen = abrir_subida(io.BytesIO(zf.read(n)))
                    barra.progress((k + 1) / len(nombres_zip))
                    if imagen is None:
                        ilegibles.append(n)
                        continue
                    p = gdc.predecir_lote(modelo, [imagen])[0]
                    reales.append(mapa[n.rstrip("/").split("/")[-2]])
                    predichas.append(int(np.argmax(p)))
                    confianzas.append(float(np.max(p)))
                    archivos_ev.append(n.split("/")[-1])
                barra.empty()
                if ilegibles:
                    st.caption(f"Se omitieron {len(ilegibles)} archivos que no se pudieron abrir como imagen.")
                if reales:
                    res = gdc.metricas(reales, predichas, len(etiquetas))
                    aciertos = int(np.trace(res["matriz"]))
                    st.markdown(f"La versión **{version}** acertó **{aciertos} de {len(reales)}** "
                                f"({pct(res['exactitud'])}). Precisión macro {pct(res['precision_macro'])}, "
                                f"recall macro {pct(res['recall_macro'])}, F1 macro {coma(res['f1_macro'])}.")
                    st.dataframe(pd.DataFrame(res["matriz"], index=pd.Index(etiquetas, name="Real"),
                                              columns=etiquetas), width="stretch")
                    st.dataframe(pd.DataFrame({"Precisión": [pct(x) for x in res["precision"]],
                                               "Recall": [pct(x) for x in res["recall"]],
                                               "F1": [coma(x) for x in res["f1"]], "Imágenes": res["n"]},
                                              index=pd.Index(etiquetas, name="Clase")), width="stretch")
                    reales_a, predichas_a = np.array(reales), np.array(predichas)
                    errores = pd.DataFrame({"Archivo": archivos_ev, "Era": [etiquetas[k] for k in reales],
                                            "Dijo": [etiquetas[k] for k in predichas],
                                            "Confianza": [pct(c) for c in confianzas]})[reales_a != predichas_a]
                    with st.expander(f"Ver las {len(errores)} imágenes mal leídas"):
                        st.dataframe(errores, hide_index=True, width="stretch")

# --------------------------------------------------------------------------- 4 · servicio
with servicio:
    st.markdown(f"""
Cualquier programa que use el modelo, esta app o una API, sigue los mismos cuatro pasos:

1. **Recibe** una imagen PNG, JPG, BMP o WEBP de al menos {gdc.MINIMO_PX} píxeles por lado.
2. **La prepara**: la pasa a color RGB, la recorta al centro en {gdc.TAM[0]} × {gdc.TAM[1]} y lleva cada píxel
   al rango de −1 a 1.
3. **La lee** con la versión elegida ({version}), que devuelve {len(etiquetas)} probabilidades.
4. **Responde** con la clase más probable, la confianza, todas las probabilidades y la versión que leyó.

La versión va en cada respuesta: sin ella no se puede saber después qué modelo dijo qué.
""")
    izq, der = st.columns(2, gap="large")
    with izq:
        st.markdown("**Orden de las clases en esta versión**")
        st.dataframe(pd.DataFrame({"Salida": range(len(etiquetas)), "Clase": etiquetas}), hide_index=True)
        ruta_contrato = os.path.join(DIR_APP, "models", "contrato_inferencia.json")
        if os.path.exists(ruta_contrato):
            with st.expander("contrato_inferencia.json"):
                st.json(leer_json(ruta_contrato))
    with der:
        ruta_meta = os.path.join(info["ruta"], "metadata.json")
        if os.path.exists(ruta_meta):
            with st.expander(f"metadata.json de {version}"):
                st.json(leer_json(ruta_meta))
    st.markdown("""
| | Qué es | En este proyecto |
|---|---|---|
| Entrenamiento | Ajustar los pesos con datos etiquetados | Teachable Machine y Colab |
| Inferencia | Usar el modelo ya entrenado con datos nuevos | `glaucoma_detector_core.inferir()` |
| Interfaz | Pantalla para que una persona use el modelo | Esta app |
| API | Acceso para que otro programa use el modelo | FastAPI (`api.py`) |
""")