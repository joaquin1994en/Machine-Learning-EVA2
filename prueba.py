import numpy as np
import os
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array

def cargar_imagen(ruta_imagen):
    img = load_img(ruta_imagen, target_size=(150, 150))  # Cambia según el tamaño esperado
    img_array = img_to_array(img) / 255.0  # Normalizar
    img_array = np.expand_dims(img_array, axis=0)  # Añadir dimensión para el batch
    return img_array

def predecir_imagen(modelo, ruta_imagen):
    imagen = cargar_imagen(ruta_imagen)
    prediccion = modelo.predict(imagen)
    return prediccion

# Cargar el modelo
modelo = load_model('modelo_con_aumento.keras') #cambiar al modelo deseado

# Ruta de la carpeta de prueba
carpeta_prueba = 'pruebas'  # Cambia esto

# Lista de clases
clases = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']  # Cambia según tus clases
resultados = []
# Probar todas las imágenes en la carpeta
for nombre_imagen in os.listdir(carpeta_prueba):
    ruta_imagen = os.path.join(carpeta_prueba, nombre_imagen)
    
    
    if ruta_imagen.lower().endswith(('.png', '.jpg', '.jpeg')):  # Verifica que sea una imagen
        resultado = predecir_imagen(modelo, ruta_imagen)
        prediccion_clase = clases[np.argmax(resultado)]
        resultados.append((nombre_imagen, prediccion_clase))
        print(f"La imagen '{nombre_imagen}' es de clase: {prediccion_clase}")
print(resultados)