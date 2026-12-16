"""
glaucoma_detector_core.py · Lógica compartida de Glaucoma-Detector (sin interfaz)
---------------------------------------------------------------------------------
Contrato de inferencia:
  entrada        → una imagen (PNG, JPG, JPEG, BMP o WEBP)
  procesamiento  → RGB · recorte centrado a 224×224 (ImageOps.fit, LANCZOS) · píxeles a [-1, 1]
  modelo         → Keras 2 .h5 exportado por Teachable Machine o reentrenado en Colab (se abre con tf_keras)
                   o su versión liviana .tflite, que se abre con LiteRT sin requerir TensorFlow completo
  salida         → clase, confianza, probabilidades por clase y versión usada

Prototipo educativo: NO es un dispositivo médico ni un diagnóstico.
"""

from __future__ import annotations

import io
import json
import os
import time
import unicodedata
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

TAM = (224, 224)
EXTENSIONES = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
MINIMO_PX = 64
AVISO = "Prototipo educativo. No es un diagnóstico médico."

# Palabras clave para normalizar etiquetas recortadas o carpetas de prueba de glaucoma.
# Ajusta o amplía estas claves según los nombres exactos de tus clases en Teachable Machine.
CLAVES = {
    "glaucoma": "Glaucoma",
    "sano": "Sano",
    "salud": "Sano",
    "healthy": "Sano",
    "normal": "Normal",
    "sospech": "Sospecha de glaucoma",
    "borderline": "Sospecha de glaucoma",
    "suspect": "Sospecha de glaucoma",
}


def sin_tildes(texto: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", texto) if unicodedata.category(c) != "Mn")


def nombre_limpio(texto: str) -> str:
    t = sin_tildes(texto).lower().strip()
    for clave, nombre in CLAVES.items():
        if clave in t:
            return nombre
    return texto.strip()


def leer_etiquetas(texto: str, limpiar: bool = True) -> list[str]:
    """Convierte líneas de labels.txt (p. ej. '0 Glaucoma') en lista ordenada de clases."""
    etiquetas = []
    for linea in texto.splitlines():
        linea = linea.strip()
        if not linea:
            continue
        partes = linea.split(" ", 1)
        e = partes[1].strip() if len(partes) == 2 and partes[0].isdigit() else linea
        etiquetas.append(nombre_limpio(e) if limpiar else e)
    return etiquetas


def cargar_modelo(ruta_h5: str):
    """Abre un .h5 de Keras 2. Con TensorFlow ≥ 2.16 se usa tf_keras o compatibilidad de DepthwiseConv2D."""
    try:
        import tf_keras
        return tf_keras.models.load_model(ruta_h5, compile=False)
    except ImportError:
        pass
    import tensorflow as tf

    class DepthwiseConv2DCompat(tf.keras.layers.DepthwiseConv2D):
        def __init__(self, *args, groups=None, **kwargs):  # noqa: ARG002
            super().__init__(*args, **kwargs)

    return tf.keras.models.load_model(
        ruta_h5,
        compile=False,
        custom_objects={"DepthwiseConv2D": DepthwiseConv2DCompat},
    )


class ModeloTFLite:
    """Envuelve un modelo .tflite para usarlo igual que uno de Keras: modelo.predict(x)."""

    def __init__(self, ruta_tflite: str):
        from ai_edge_litert.interpreter import Interpreter

        self.interprete = Interpreter(model_path=ruta_tflite)
        self.interprete.allocate_tensors()
        self.entrada = self.interprete.get_input_details()[0]
        self.salida = self.interprete.get_output_details()[0]

    def predict(self, x, verbose=0):  # noqa: ARG002 · misma firma que Keras
        x = np.asarray(x, dtype=np.float32)
        filas = []
        for i in range(len(x)):
            self.interprete.set_tensor(self.entrada["index"], x[i : i + 1])
            self.interprete.invoke()
            filas.append(self.interprete.get_tensor(self.salida["index"])[0].copy())
        return np.stack(filas)


def cargar_modelo_tflite(ruta_tflite: str) -> ModeloTFLite:
    return ModeloTFLite(ruta_tflite)


def preparar(imagen: Image.Image) -> np.ndarray:
    imagen = imagen.convert("RGB")
    imagen = ImageOps.fit(imagen, TAM, Image.Resampling.LANCZOS)
    return (np.asarray(imagen, dtype=np.float32) / 127.5) - 1.0


def abrir_imagen(entrada) -> Image.Image:
    if isinstance(entrada, Image.Image):
        return entrada
    if isinstance(entrada, (bytes, bytearray)):
        return Image.open(io.BytesIO(entrada))
    return Image.open(entrada)


def inferir(modelo, etiquetas: list[str], entrada, version: str) -> dict:
    """Función de inferencia reutilizable: devuelve el resultado según el contrato."""
    imagen = abrir_imagen(entrada)
    if min(imagen.size) < MINIMO_PX:
        raise ValueError(f"La imagen es demasiado pequeña (mínimo {MINIMO_PX} px por lado).")
    t0 = time.perf_counter()
    probs = modelo.predict(preparar(imagen)[np.newaxis], verbose=0)[0]
    k = int(np.argmax(probs))
    return {
        "clase": etiquetas[k],
        "confianza": float(probs[k]),
        "probabilidades": {e: float(p) for e, p in zip(etiquetas, probs)},
        "version": version,
        "tiempo_ms": round((time.perf_counter() - t0) * 1000, 1),
        "aviso": AVISO,
    }


def predecir_lote(modelo, imagenes: list) -> np.ndarray:
    return modelo.predict(np.stack([preparar(abrir_imagen(i)) for i in imagenes]), verbose=0)


# --------------------------------------------------------------------- registro de versiones
def descubrir_versiones(raiz: str | os.PathLike = ".") -> dict:
    """Lee models/registro.json; si no existe, busca subcarpetas en models/ o keras_model.h5 en la raíz."""
    raiz = Path(raiz)
    carpeta = raiz / "models"
    registro = {"recomendada": None, "versiones": {}, "prueba": None}
    archivo = carpeta / "registro.json"
    if archivo.exists():
        datos = json.loads(archivo.read_text(encoding="utf-8"))
        registro["recomendada"] = datos.get("recomendada")
        registro["prueba"] = datos.get("prueba")
        for v in datos.get("versiones", []):
            ruta = carpeta / v["version"]
            if (ruta / "keras_model.h5").exists():
                registro["versiones"][v["version"]] = {**v, "ruta": str(ruta)}
    if carpeta.exists():
        for ruta in sorted(p for p in carpeta.iterdir() if p.is_dir()):
            if ruta.name not in registro["versiones"] and (ruta / "keras_model.h5").exists():
                meta = ruta / "metadata.json"
                info = json.loads(meta.read_text(encoding="utf-8")) if meta.exists() else {}
                registro["versiones"][ruta.name] = {"version": ruta.name, **info, "ruta": str(ruta)}
    if not registro["versiones"] and (raiz / "keras_model.h5").exists():
        registro["versiones"]["v1"] = {
            "version": "v1",
            "descripcion": "Modelo de Teachable Machine",
            "ruta": str(raiz),
        }
    if registro["recomendada"] not in registro["versiones"] and registro["versiones"]:
        registro["recomendada"] = next(iter(registro["versiones"]))
    return registro


# --------------------------------------------------------------------- métricas
def _promedio_seguro(valores: np.ndarray, mascara: np.ndarray) -> float:
    return float(valores[mascara].mean()) if np.any(mascara) else 0.0


def metricas(reales, predichas, n_clases: int) -> dict:
    """Matriz de confusión y métricas por clase. Las clases sin ejemplos no cuentan en los promedios."""
    reales, predichas = np.asarray(reales), np.asarray(predichas)
    matriz = np.zeros((n_clases, n_clases), dtype=int)
    for a, b in zip(reales, predichas):
        matriz[a, b] += 1
    aciertos = np.diag(matriz).astype(float)
    predichos, reales_n = matriz.sum(axis=0), matriz.sum(axis=1)
    precision = np.divide(aciertos, predichos, out=np.zeros(n_clases), where=predichos > 0)
    recall = np.divide(aciertos, reales_n, out=np.zeros(n_clases), where=reales_n > 0)
    suma = precision + recall
    f1 = np.divide(2 * precision * recall, suma, out=np.zeros(n_clases), where=suma > 0)
    presentes = reales_n > 0
    return {
        "matriz": matriz,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "n": reales_n,
        "exactitud": float((reales == predichas).mean()) if len(reales) else 0.0,
        "precision_macro": _promedio_seguro(precision, presentes),
        "recall_macro": _promedio_seguro(recall, presentes),
        "f1_macro": _promedio_seguro(f1, presentes),
    }