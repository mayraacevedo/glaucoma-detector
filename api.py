"""
api.py · Servicio de inferencia de glaucoma_detector 
------------------------------------------------------


Endpoints
  GET  /            → bienvenida y enlaces útiles
  GET  /salud       → ¿el servicio está vivo y el modelo cargado?
  GET  /versiones   → versiones disponibles y cuál es la recomendada
  GET  /contrato    → qué recibe y qué devuelve el servicio
  POST /predecir    → recibe una imagen y devuelve la predicción (JSON)
  GET  /docs        → documentación interactiva (Swagger), la genera FastAPI

Usa los modelos .tflite (models/v1/model.tflite…): pesan lo mismo, dan las mismas probabilidades
y la API ocupa ~50 MB de RAM en vez de ~700 MB con TensorFlow. Así cabe en el plan gratuito de Render.

Variables de entorno (se configuran en Render → Environment)
  VERSION_MODELO   versión que se usa si la petición no pide otra (por defecto, la recomendada)

Correrla en tu computador:  uvicorn api:app --reload   →  http://127.0.0.1:8000/docs

Prototipo educativo: NO es un dispositivo médico ni un diagnóstico.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import UnidentifiedImageError

import glaucoma_detector_core as rc

RAIZ = Path(__file__).parent
REGISTRO = rc.descubrir_versiones(RAIZ)
VERSIONES = REGISTRO["versiones"]
VERSION_POR_DEFECTO = os.getenv("VERSION_MODELO") or REGISTRO["recomendada"]
INICIO = time.time()

# Los modelos se cargan una sola vez y se guardan en memoria (caché).
_modelos: dict[str, tuple] = {}


def obtener_modelo(version: str):
    if version not in VERSIONES:
        raise HTTPException(status_code=404,
                            detail=f"La versión '{version}' no existe. Disponibles: {sorted(VERSIONES)}")
    if version not in _modelos:
        carpeta = Path(VERSIONES[version]["ruta"])
        ruta = carpeta / "model.tflite"
        if not ruta.exists():
            raise HTTPException(status_code=500, detail=f"Falta {ruta.relative_to(RAIZ)}. Conviértelo con el notebook de la clase 9.")
        modelo = rc.cargar_modelo_tflite(str(ruta))
        etiquetas = rc.leer_etiquetas((carpeta / "labels.txt").read_text(encoding="utf-8"))
        _modelos[version] = (modelo, etiquetas)
    return _modelos[version]


@asynccontextmanager
async def ciclo_de_vida(app: FastAPI):
    """Al arrancar carga la versión por defecto, para que la primera predicción sea rápida."""
    if VERSION_POR_DEFECTO:
        obtener_modelo(VERSION_POR_DEFECTO)
    yield


app = FastAPI(
    lifespan=ciclo_de_vida,
    title="glaucoma_detector IA · servicio de inferencia",
    version="1.0",
    description="Clasifica imagenes de ojos en Normal, Temprana, Avanzado. "
                "**Prototipo educativo: no es un dispositivo médico ni un diagnóstico.**",
)

# CORS: permite que una página web de otro dominio (por ejemplo, tu app) llame a esta API.
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/")
def inicio():
    return {"servicio": "glaucoma_detector IA", "estado": "activo", "documentacion": "/docs",
            "endpoints": ["/salud", "/versiones", "/contrato", "/predecir"], "aviso": rc.AVISO}


@app.get("/salud")
def salud():
    return {"estado": "ok", "modelos_en_memoria": sorted(_modelos),
            "version_por_defecto": VERSION_POR_DEFECTO,
            "segundos_encendido": round(time.time() - INICIO)}


@app.get("/versiones")
def versiones():
    detalle = []
    for v, info in VERSIONES.items():
        prueba = (info.get("metricas") or {}).get("prueba", {})
        detalle.append({"version": v, "descripcion": info.get("descripcion"),
                        "exactitud_prueba": prueba.get("accuracy"), "f1_macro_prueba": prueba.get("f1_macro")})
    return {"recomendada": REGISTRO["recomendada"], "por_defecto": VERSION_POR_DEFECTO, "versiones": detalle}


@app.get("/contrato")
def contrato():
    archivo = RAIZ / "models" / "contrato_inferencia.json"
    if archivo.exists():
        return json.loads(archivo.read_text(encoding="utf-8"))
    return {"entrada": "imagen PNG/JPG", "salida": ["clase", "confianza", "probabilidades", "version"]}


@app.post("/predecir")
async def predecir(archivo: UploadFile = File(..., description="Imagen en PNG, JPG, JPEG, BMP o WEBP"),
                   version: str | None = Query(None, description="v1, v2, v3… Si no la envías, se usa la versión por defecto")):
    version = version or VERSION_POR_DEFECTO
    modelo, etiquetas = obtener_modelo(version)
    contenido = await archivo.read()
    if not contenido:
        raise HTTPException(status_code=400, detail="El archivo llegó vacío.")
    try:
        resultado = rc.inferir(modelo, etiquetas, contenido, version)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except UnidentifiedImageError:
        raise HTTPException(status_code=422, detail="No se pudo leer la imagen. Envía un PNG o JPG.")
    resultado["archivo"] = archivo.filename
    return resultado
