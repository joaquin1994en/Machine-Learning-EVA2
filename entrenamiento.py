import os
import shutil
import random
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import confusion_matrix, roc_curve, auc
import seaborn as sns
from tensorflow.keras.callbacks import ModelCheckpoint
from sklearn.metrics import precision_recall_curve, average_precision_score

# Configurar rutas
dataset_dir = 'dataset'  # Cambia esto a la ruta de tu dataset
train_dir = 'train'  # Cambia esto a la ruta del directorio de entrenamiento
val_dir = 'val'      # Cambia esto a la ruta del directorio de validación

# Función para dividir el dataset en entrenamiento y validación (80/20)
def dividir_dataset(dataset_dir, train_dir, val_dir, split_ratio=0.2):
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(val_dir, exist_ok=True)

    clases = os.listdir(dataset_dir)

    for clase in clases:
        clase_dir = os.path.join(dataset_dir, clase)
        
        if os.path.isdir(clase_dir):
            imagenes = os.listdir(clase_dir)
            random.shuffle(imagenes)  # Mezclar imágenes aleatoriamente

            num_val = int(len(imagenes) * split_ratio)
            num_train = len(imagenes) - num_val

            os.makedirs(os.path.join(train_dir, clase), exist_ok=True)
            os.makedirs(os.path.join(val_dir, clase), exist_ok=True)

            for i, imagen in enumerate(imagenes):
                src_path = os.path.join(clase_dir, imagen)

                # Verificar si el archivo de origen existe
                if not os.path.isfile(src_path):
                    print(f"No se encontró el archivo: {src_path}")
                    continue

                if i < num_train:
                    dst_path = os.path.join(train_dir, clase, imagen)
                else:
                    dst_path = os.path.join(val_dir, clase, imagen)

                # Crear el directorio de destino si no existe
                os.makedirs(os.path.dirname(dst_path), exist_ok=True)

                try:
                    shutil.move(src_path, dst_path)
                except Exception as e:
                    print(f"Error moviendo {src_path} a {dst_path}: {e}")

# Dividir el dataset
dividir_dataset(dataset_dir, train_dir, val_dir)

# Aumentaciones de datos
def create_data_generator(image_dir):
    datagen = ImageDataGenerator(
        rescale=1./255, # Normalizar
        rotation_range=20, # Rotar
        width_shift_range=0.2, # Desplazar horizontalmente
        height_shift_range=0.2, # Desplazar verticalmente
        shear_range=0.2, # Cizallar
        zoom_range=0.2, # Acercar
        horizontal_flip=True, # Voltear horizontalmente
        fill_mode='nearest'
    )
    return datagen.flow_from_directory(
        image_dir,
        target_size=(150, 150),  # Cambia según el tamaño esperado
        batch_size=32,
        class_mode='categorical'
    )

# Construir el modelo
def build_model(num_classes):
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=(150, 150, 3)),
        MaxPooling2D(pool_size=(2, 2)),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D(pool_size=(2, 2)),
        Conv2D(128, (3, 3), activation='relu'),
        MaxPooling2D(pool_size=(2, 2)),
        Flatten(),
        Dense(128, activation='relu'),
        Dense(num_classes, activation='softmax')  # Cambia 'softmax' si es binario
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

# Entrenamiento del modelo
def train_model():
    clases = os.listdir(dataset_dir)
    num_classes = len(clases)

    train_generator = create_data_generator(train_dir)
    val_generator = create_data_generator(val_dir)

    model = build_model(num_classes)

    # Guardar el mejor modelo
    checkpoint = ModelCheckpoint('modelo_con_aumento.keras', save_best_only=True)

    history = model.fit(
        train_generator,
        validation_data=val_generator,
        epochs=10,  
        callbacks=[checkpoint]
    )

    return model, history, val_generator  # Devolver el modelo, historia y generador de validación

def evaluate_model(model, val_generator):
    # Obtener las predicciones
    val_steps = int(np.ceil(val_generator.samples / val_generator.batch_size)) # Ajuste aquí
    y_pred = model.predict(val_generator, steps=val_steps)
    
    # Obtener las etiquetas verdaderas
    y_true = val_generator.classes
    y_pred_classes = np.argmax(y_pred, axis=1)

    return y_true, y_pred_classes, y_pred

# Matriz de confusión
def plot_confusion_matrix(y_true, y_pred_classes, class_indices):
    cm = confusion_matrix(y_true, y_pred_classes)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_indices.keys(), yticklabels=class_indices.keys())
    plt.title('Matriz de Confusión')
    plt.xlabel('Predicción')
    plt.ylabel('Realidad')
    plt.show()

# Curva de Precisión y Recuperación
def plot_precision_recall(y_true, y_pred, num_classes):
    if num_classes > 2:
        # Convertir las predicciones en probabilidades
        y_pred = y_pred  # Ya es la salida softmax del modelo
        for i in range(num_classes):
            # Calcular precisión y recuperación
            precision, recall, _ = precision_recall_curve(y_true == i, y_pred[:, i])
            average_precision = average_precision_score(y_true == i, y_pred[:, i])
            
            plt.plot(recall, precision, label=f'Clase {i} (AP = {average_precision:.2f})')
        
        plt.xlabel('Recall')
        plt.ylabel('Precisión')
        plt.title('Curvas de Precisión y Recuperación por Clase')
        plt.legend()
        plt.show()
    else:
        print("La curva de precisión y recuperación no se aplica para problemas binarios.")


# Ejecutar el entrenamiento
model, history, val_generator = train_model()

# Evaluar el modelo y graficar matriz de confusión y curva de precisión-recall
y_true, y_pred_classes, y_pred = evaluate_model(model, val_generator)

# Graficar matriz de confusión
plot_confusion_matrix(y_true, y_pred_classes, val_generator.class_indices)

# Graficar curva de precisión y recuperación
plot_precision_recall(y_true, y_pred, len(val_generator.class_indices))

# Graficar curvas de entrenamiento y validación
plt.figure(figsize=(12, 4))

# Gráfica de precisión
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Precisión de Entrenamiento')
plt.plot(history.history['val_accuracy'], label='Precisión de Validación')
plt.title('Precisión del Modelo')
plt.xlabel('Épocas')
plt.ylabel('Precisión')
plt.legend()

# Gráfica de pérdida
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Pérdida de Entrenamiento')
plt.plot(history.history['val_loss'], label='Pérdida de Validación')
plt.title('Pérdida del Modelo')
plt.xlabel('Épocas')
plt.ylabel('Pérdida')
plt.legend()

plt.tight_layout()
plt.show()