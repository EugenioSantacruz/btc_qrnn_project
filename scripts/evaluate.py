import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"

import tensorflow as tf
import tensorflow_quantum as tfq
import cirq
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


# Importar nuestras clases
from data_processing import QuantumFinancialProcessor
from qrnn_model import PureQRNNBuilder
from train import convert_to_tfq_tensors

def run_evaluation():
    print("=== INICIANDO EVALUACIÓN DE LA QRNN PURA ===")
    
    # 1. Cargar Datos (Mismo subset que en el entrenamiento para coherencia)
    DATA_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'datos_btc_eth_unificados.csv')
    processor = QuantumFinancialProcessor(sequence_length=4, n_components=3)
    
    full_df = pd.read_csv(DATA_PATH)
    subset_df = full_df.tail(100000) 
    X_train, y_train, X_test, y_test = processor.process_data_from_df(subset_df)
    
    # 2. Reconstruir la Arquitectura
    builder = PureQRNNBuilder(sequence_length=4, n_features=3, n_hidden_qubits=2)
    
    # 3. Cargar el Modelo y los Pesos
    print("\nCargando arquitectura y pesos guardados...")
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(), dtype=tf.string),
        tfq.layers.PQC(builder.circuit, builder.observable)
    ])
    
    weights_path = 'models/best_pure_qrnn.h5'
    if not os.path.exists(weights_path):
        print(f"Error: No se encontró el archivo de pesos en {weights_path}. ¿Terminó el entrenamiento?")
        return
        
    model.load_weights(weights_path)
    print("¡Pesos cargados con éxito!")
    
    # 4. Preparar datos de Test para Predicción
    X_test_tfq = convert_to_tfq_tensors(X_test, builder)
    
    # 5. Realizar Predicciones
    print("\nRealizando predicciones sobre el conjunto de test...")
    predictions_scaled = model.predict(X_test_tfq)
    
    # 6. Transformación Inversa (Volver a USD)
    y_test_real = processor.inverse_transform_target(y_test)
    predictions_real = processor.inverse_transform_target(predictions_scaled)
    
    # 7. Visualización Avanzada
    print("\nCalculando métricas y generando gráficos avanzados...")
    
    # Asegurar que sean arreglos planos (1D arrays)
    y_true = y_test_real.flatten()
    y_pred = predictions_real.flatten()
    
    # Calcular Métricas Generales
    mae = np.mean(np.abs(y_true - y_pred))
    rmse = np.sqrt(np.mean((y_true - y_pred)**2))
    
    os.makedirs('outputs', exist_ok=True)
    
    # --- GRÁFICO 1: General con Métricas ---
    plt.figure(figsize=(15, 7))
    plt.plot(y_true, label='Precio Real (BTC)', color='blue', alpha=0.5, linewidth=1)
    plt.plot(y_pred, label='Predicción QRNN Pura', color='orange', linestyle='--', linewidth=1)
    plt.title('QRNN Pura - Visión General de Predicción de Pruebas')
    plt.xlabel('Tiempo (Minutos de Test)')
    plt.ylabel('Precio (USD)')
    plt.legend(loc='upper right')
    plt.grid(True, which='both', linestyle='--', alpha=0.5)
    
    # Añadir caja de texto con métricas
    textstr = f'Error Medio (EAM): ${mae:.2f}\nError Cuadr. Medio (RECM): ${rmse:.2f}'
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
    plt.gca().text(0.02, 0.95, textstr, transform=plt.gca().transAxes, fontsize=12,
            verticalalignment='top', bbox=props)
            
    plt.savefig('outputs/plot_01_general.png', bbox_inches='tight')
    plt.close()
    
    # --- Lógica de Búsqueda de Mejor/Peor Ventana ---
    window_size = 150
    errors = np.abs(y_true - y_pred)
    
    # Calcular el error medio en ventanas de 150 pasos
    rolling_errors = np.convolve(errors, np.ones(window_size)/window_size, mode='valid')
    
    best_idx = np.argmin(rolling_errors) # Índice inicial de la mejor ventana
    worst_idx = np.argmax(rolling_errors) # Índice inicial de la peor ventana
    
    # --- GRÁFICO 2: Mejor Ventana ---
    plt.figure(figsize=(12, 6))
    plt.plot(range(best_idx, best_idx + window_size), y_true[best_idx:best_idx + window_size], label='Precio Real', color='blue', marker='o', markersize=3)
    plt.plot(range(best_idx, best_idx + window_size), y_pred[best_idx:best_idx + window_size], label='Predicción', color='orange', linestyle='--', marker='x', markersize=3)
    plt.title(f'Mejor Ventana (150 minutos) - Error Medio Absoluto: ${rolling_errors[best_idx]:.2f}')
    plt.xlabel('Tiempo (Minuto exacto en Dataset de Prueba)')
    plt.ylabel('Precio (USD)')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.savefig('outputs/plot_02_mejor_ventana.png', bbox_inches='tight')
    plt.close()
    
    # --- GRÁFICO 3: Peor Ventana ---
    plt.figure(figsize=(12, 6))
    plt.plot(range(worst_idx, worst_idx + window_size), y_true[worst_idx:worst_idx + window_size], label='Precio Real', color='blue', marker='o', markersize=3)
    plt.plot(range(worst_idx, worst_idx + window_size), y_pred[worst_idx:worst_idx + window_size], label='Predicción', color='orange', linestyle='--', marker='x', markersize=3)
    plt.title(f'Peor Ventana (150 minutos) - Error Medio Absoluto: ${rolling_errors[worst_idx]:.2f}')
    plt.xlabel('Tiempo (Minuto exacto en Dataset de Prueba)')
    plt.ylabel('Precio (USD)')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.savefig('outputs/plot_03_peor_ventana.png', bbox_inches='tight')
    plt.close()
    
    # --- GRÁFICO 4: Scatter Plot (Dispersión) ---
    plt.figure(figsize=(8, 8))
    plt.scatter(y_true, y_pred, alpha=0.3, color='purple', s=4)
    
    # Dibujar la línea ideal de y=x
    min_val = min(np.min(y_true), np.min(y_pred))
    max_val = max(np.max(y_true), np.max(y_pred))
    plt.plot([min_val, max_val], [min_val, max_val], color='red', linestyle='--', linewidth=2, label='Predicción Perfecta (y=x)')
    
    plt.title('Gráfico de Dispersión: Precio Real vs. Predicción')
    plt.xlabel('Precio Real ($ USD)')
    plt.ylabel('Precio Predicho ($ USD)')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.savefig('outputs/plot_04_dispersion.png', bbox_inches='tight')
    plt.close()
    
    # --- GRÁFICO 5: Residuales en el tiempo ---
    plt.figure(figsize=(15, 5))
    residuals = y_true - y_pred
    plt.plot(residuals, color='red', alpha=0.7, linewidth=0.8)
    plt.axhline(0, color='black', linestyle='--', linewidth=2)
    plt.title('Errores Residuales (Precio Real - Precio Predicho)')
    plt.xlabel('Tiempo (Minutos de Test)')
    plt.ylabel('Error ($ USD)')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.savefig('outputs/plot_05_residuales.png', bbox_inches='tight')
    plt.close()
    
    # --- GRÁFICO 6: Últimos 300 Puntos ---
    plt.figure(figsize=(15, 6))
    num_points = min(300, len(y_true))
    # Eje X ajustado para mostrar el tramo final correcto
    x_range = range(len(y_true) - num_points, len(y_true))
    plt.plot(x_range, y_true[-num_points:], label='Precio Real', color='blue', linewidth=1.5, marker='o', markersize=3)
    plt.plot(x_range, y_pred[-num_points:], label='Predicho', color='orange', linestyle='--', linewidth=1.5, marker='x', markersize=3)
    plt.title('Acercamiento Final: Últimos 300 Puntos (Minutos) del Dataset')
    plt.xlabel('Tiempo (Minutos de Test)')
    plt.ylabel('Precio ($ USD)')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.savefig('outputs/plot_06_ultimos_300.png', bbox_inches='tight')
    plt.close()
    
    print("\n¡Evaluación avanzada completa! 6 Gráficos generados en la carpeta outputs/")
    
    # Mostrar una muestra de valores
    print("\nMuestra de resultados (Últimos 5 pasos):")
    for i in range(-5, 0):
        print(f"Real: ${y_true[i]:.2f} | Predicho: ${y_pred[i]:.2f}")

if __name__ == "__main__":
    run_evaluation()
