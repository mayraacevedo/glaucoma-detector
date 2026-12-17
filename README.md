# Glaucoma-Detector

## Equipo

- Mayra Acevedo
- Luis Londoño

## Problema

Clasifica imágenes de fondo de ojo (retinografías) en tres niveles: normal, glaucoma temprano y glaucoma avanzado.

El glaucoma puede avanzar sin síntomas evidentes. Una herramienta como esta podría, en el futuro y con validación clínica, ayudar a personal de salud a decidir qué pacientes remitir primero a oftalmología.

## Datos

- **Clases:** Normal, Early (temprano) y Advanced (avanzado).
- **Imágenes por clase:** Entrenamiento: Normal 1843, Early 645, Advanced 1056.  Test: Normal 69, Early 26, Advanced 59
- **Cómo las revisamos:** Revisamos que fueran imagenes claras, sin mucho ruido, nítidas
- **Cómo las dividimos:** El dataset ya tenia la división según la condición ocular

## Modelo

- **Herramienta:** Teachable Machine. Se exporta en formato Keras (`.h5`) y TensorFlow Lite (`.tflite`).
- **Cómo lo entrenamos:** Epocas 50, Tamaño del lote 16, Tasa de aprendizaje 0.001
- **Cómo sabemos si funciona:** Revisamos las graficas que nos brinda Teachable Machine verificando el Accuracy y la perdida, tambien revisamos la matriz de confusión verificando la cantidad de cada clase y validamos la precisión por clase.
Adicional cargamos imagenes del grupo de pruebas para verificar que si clasificara bien en la mayoría de casos

## Servicio

- **Dónde está la demo:** https://glaucoma-detector-web.onrender.com/
- **Cómo se usa:** abre la demo, sube una imagen (PNG, JPG, BMP o WEBP, mínimo 64 px por lado) y revisa la clase y la confianza. Si la confianza es menor al 60 %, la app avisa que el modelo duda.

## Resultados y límites

- **Qué funcionó:** Entrenamiento del modelo con imagenes clasificadas, generación del tflite, publicación de la API y el front en Render
- **Dónde falla:** La clase Early es la que tiene un porcentaje de accuracy menor y el modelo responde siempre una de las tres clases así la imagen no sea una retinografía
- **Qué nos faltó:** Entrenar más versiones de modelos, probar con imagenes de otras fuentes, limpiar el dataset
