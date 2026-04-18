import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"

import tensorflow as tf
import tensorflow_quantum as tfq
import cirq
import numpy as np
import time
import matplotlib.pyplot as plt
import pandas as pd
from datetime import datetime
import shutil
# Importar nuestras clases personalizadas
from data_processing import QuantumFinancialProcessor
from qrnn_model import PureQRNNBuilder

def convert_to_tfq_tensors(X_data, builder):
    """
    Convierte el array clásico X en circuitos instanciados con los datos de entrada
    y devuelve un tensor de TensorFlow Quantum (necesario para la capa PQC).
    """
    print("Codificando datos numéricos en Circuitos de Cirq...")
    circuits = []
    
    # Recuperamos los nombres de los símbolos de datos ('x_t0_0', 'x_t1_0', etc)
    data_symbols = builder.data_symbols
    
    for row in X_data:
        # Aplanar la ventana de datos de matriz a vector
        flat_x = row.flatten() 
        
        # Crear un circuito vacío y llenarlo inyectando los datos como si fuesen 'constantes' en las rotaciones
        # para este específico punto de datos.
        resolved_circuit = cirq.Circuit()
        
        # En vez de construir de 0, usamos resolver. 
        # Extraemos las operaciones que solo involucran codificación de datos.
        # Una forma óptima es inyectar en TFQ usando `cirq.resolve_parameters`
        resolver = {sym: val for sym, val in zip(data_symbols, flat_x)}
        
        # Construir el circuito asignándole los valores fijos de entrada
        resolved = cirq.resolve_parameters(builder.circuit, resolver)
        circuits.append(resolved)
        
    return tfq.convert_to_tensor(circuits)

def run_training():
    print("=== INICIANDO PIPELINE DE ENTRENAMIENTO QML ===")
    
    # 1. Preparar Datos
    DATA_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'datos_btc_eth_unificados.csv')
    
    # OPCIÓN DE OPTIMIZACIÓN: Aumentamos a 120k registros a pedido del usuario evaluando con Early Stopping estricto
    processor = QuantumFinancialProcessor(sequence_length=4, n_components=3)
    full_df = pd.read_csv(DATA_PATH)
    subset_df = full_df.tail(120000) # Tomamos 120k registros
    
    # Guardamos temporalmente el subset para que el procesador lo lea o lo pasamos directamente
    # Modificamos el procesador para que acepte un DataFrame opcionalmente
    X_train, y_train, X_test, y_test = processor.process_data_from_df(subset_df)
    
    # 2. Construir la Arquitectura de QRNN Pura
    builder = PureQRNNBuilder(sequence_length=4, n_features=3, n_hidden_qubits=2)
    
    # 3. Transformación exigida por TensorFlow Quantum
    # TF Quantum requiere que los "datos" sean ingresados como tensores de circuitos (estados).
    print("\nTransformando Datos de Entrenamiento a Tensores Cuánticos (esto puede tardar unos segundos)...")
    X_train_tfq = convert_to_tfq_tensors(X_train, builder)
    print("Transformando Datos de Test a Tensores Cuánticos...")
    X_test_tfq = convert_to_tfq_tensors(X_test, builder)
    
    # 4. Crear el Modelo Keras (Usamos la capa PQC mapeada sólo a los pesos entrenables)
    model = tf.keras.Sequential([
        # tfq.layers.PQC entrenará los "weight_symbols" que quedaron vivos en el circuito
        tf.keras.layers.Input(shape=(), dtype=tf.string), # Entrada: tensores cuánticos string
        tfq.layers.PQC(builder.circuit, builder.observable, 
                       initializer=tf.keras.initializers.RandomUniform(-np.pi, np.pi))
    ])
    
    # 5. ESTRATEGIA DE OPTIMIZACIÓN (Lo que pediste)
    optimizer = tf.keras.optimizers.Adam(learning_rate=0.01)
    
    # Usamos Mean Squared Error (MSE) según la documentación oficial del TFG
    model.compile(optimizer=optimizer, loss='mse', metrics=['mae'])
    
    # Configurar la carpeta de la corrida (Run Directory)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join('outputs', f'run_qrnn_{run_id}')
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs('models', exist_ok=True)
    
    # 6. DEFINIR CALLBACKS ALTO RENDIMIENTO
    weights_path = os.path.join(run_dir, 'best_pure_qrnn.h5')
    callbacks = [
        # A. Early Stopping: Frena estricto si no mejora (paciencia 7, mínimo 1e-7)
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            min_delta=1e-7,
            patience=7,
            restore_best_weights=True,
            verbose=1
        ),
        
        # B. ReduceLROnPlateau: Reduce la tasa de aprendizaje finamente (paciencia 3)
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,
            verbose=1
        ),
        
        # C. ModelCheckpoint: Guarda automáticamente el archivo peso más óptimo de todos en el run_dir
        tf.keras.callbacks.ModelCheckpoint(
            filepath=weights_path,
            monitor='val_loss',
            save_best_only=True,
            save_weights_only=True,
            verbose=1
        )
    ]
    
    print(f"\n¡Comenzando el Entrenamiento! Los resultados se guardarán en: {run_dir}")
    start_time = time.time()
    
    # Como la simulación cuántica pura es computacionalmente extremadamente pesada en CPU clásica,
    # probaremos primero con unas pocas épocas para verificar el flujo de los tensores.
    history = model.fit(
        x=X_train_tfq,
        y=y_train,
        epochs=100, 
        batch_size=32,
        validation_data=(X_test_tfq, y_test),
        callbacks=callbacks
    )
    
    end_time = time.time()
    execution_time = end_time - start_time
    hours, rem = divmod(execution_time, 3600)
    minutes, seconds = divmod(rem, 60)
    time_str = f"{int(hours):02d}:{int(minutes):02d}:{seconds:05.2f}"
    print(f"\nEntrenamiento finalizado. Tiempo de ejecución total: {time_str}")
    
    # Copiamos el peso óptimo a la carpeta models para que el evaluador principal no se rompa
    shutil.copyfile(weights_path, 'models/best_pure_qrnn.h5')
    print("Pesos óptimos guardados en la corrida y actualizados en 'models/best_pure_qrnn.h5'")
    
    # 7. GUARDAR HISTORIAL Y GRAFICAR PÉRDIDA LOGARÍTMICA
    hist_df = pd.DataFrame(history.history)
    csv_path = os.path.join(run_dir, 'historial_qrnn.csv')
    hist_df.to_csv(csv_path, index=False)
    print(f"Historial de entrenamiento guardado en '{csv_path}'")
    
    plt.figure(figsize=(10, 6))
    plt.plot(history.history['loss'], label='Pérdida Entrenamiento (MSE)', color='blue')
    plt.plot(history.history['val_loss'], label='Pérdida Validación (MSE)', color='red')
    plt.yscale('log')
    plt.title('Evolución de la Pérdida del Modelo QRNN (Escala Logarítmica)')
    plt.xlabel('Épocas')
    plt.ylabel('Pérdida (Escala Log)')
    plt.legend()
    plt.grid(True, which="both", ls="--", linewidth=0.5)
    
    plot_path = os.path.join(run_dir, 'perdida_del_modelo_qrnn.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Gráfico de pérdida generado en '{plot_path}'")


if __name__ == "__main__":
    run_training()
