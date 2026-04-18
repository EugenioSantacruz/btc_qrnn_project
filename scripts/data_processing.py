import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA

class QuantumFinancialProcessor:
    """
    Clase encargada de preparar los datos temporales del precio de Bitcoin/Ethereum
    para que una red neuronal cuántica PURA (QRNN) pueda procesarlos.
    """
    def __init__(self, sequence_length=4, n_components=3, target_col='btc_close'):
        # sequence_length: Pasos de tiempo cortos para la QRNN pura
        self.sequence_length = sequence_length
        self.n_components = n_components
        self.target_col = target_col
        
        # Reducción de dimensionalidad
        self.pca = PCA(n_components=self.n_components)
        
        # Escalado para Entradas Cuánticas: Los valores se traducen a ángulos de rotación de los Qubits
        self.feature_scaler = MinMaxScaler(feature_range=(0, np.pi))
        
        # Escalado para la Salida (Target): Mantener entre 0 y 1 suele ser más estable
        # para luego sacar el valor esperado del observable (que mapearemos).
        self.target_scaler = MinMaxScaler(feature_range=(0, 1))
        
    def _create_sequences(self, features, targets):
        """
        Convierte series de tiempo continuas en ventanas deslizantes (X) 
        y el valor al día siguiente (y) a predecir.
        """
        X, y = [], []
        for i in range(len(features) - self.sequence_length):
            X.append(features[i:(i + self.sequence_length)])
            y.append(targets[i + self.sequence_length])
            
        return np.array(X), np.array(y)
        
    def process_data(self, csv_path, train_split=0.8):
        """
        Flujo de preprocesamiento completo: Lectura -> PCA -> Escalado Cuántico -> Secuencias
        """
        print(f"[*] Leyendo dataset desde: {csv_path}")
        df = pd.read_csv(csv_path, index_col='timestamp', parse_dates=True)
        return self.process_data_from_df(df, train_split)

    def process_data_from_df(self, df, train_split=0.8):
        """
        Versión que acepta un DataFrame cargado (útil para subsets).
        """
        # Asegurarse de que el índice sea datetime si no lo es
        if not isinstance(df.index, pd.DatetimeIndex):
            if 'timestamp' in df.columns:
                df['timestamp'] = pd.to_datetime(df['timestamp'])
                df.set_index('timestamp', inplace=True)
            else:
                # Si no hay timestamp, usamos índice numérico pero avisamos
                print("[!] Advertencia: No se encontró índice de tiempo.")
        if self.target_col not in df.columns:
            raise ValueError(f"La columna {self.target_col} no existe en el dataset.")
        
        raw_targets = df[[self.target_col]].values
        
        # Seleccionar las variables (quitamos timestamps si quedó algo residual)
        features_df = df.select_dtypes(include=[np.number])
        
        print(f"[*] Reduciendo dimensionalidad con PCA (de {features_df.shape[1]} a {self.n_components} componentes)...")
        pca_features = self.pca.fit_transform(features_df)
        print(f"    Varianza explicada: {sum(self.pca.explained_variance_ratio_) * 100:.2f}%")
        
        print("[*] Escalando features al rango cuántico [0, π]...")
        scaled_features = self.feature_scaler.fit_transform(pca_features)
        
        print("[*] Escalando target al rango [0, 1]...")
        scaled_targets = self.target_scaler.fit_transform(raw_targets)
        
        print(f"[*] Generando secuencias de longitud {self.sequence_length}...")
        X, y = self._create_sequences(scaled_features, scaled_targets)
        
        # Partición cronológica
        split_idx = int(len(X) * train_split)
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        
        print(f"[*] Proceso completado.")
        print(f"    Shape de X_train: {X_train.shape} | y_train: {y_train.shape}")
        
        return X_train, y_train, X_test, y_test

    def inverse_transform_target(self, scaled_prices):
        """
        Convierte predicciones [0, 1] a Dólares Reales.
        """
        return self.target_scaler.inverse_transform(scaled_prices.reshape(-1, 1))

if __name__ == "__main__":
    import os
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_PATH = os.path.join(os.path.dirname(BASE_DIR), 'data', 'datos_btc_eth_unificados.csv')
    
    if os.path.exists(DATA_PATH):
        processor = QuantumFinancialProcessor()
        processor.process_data(DATA_PATH)
    else:
        print("El archivo CSV unificado no existe aún. Por favor ejecuta build_dataset.py primero.")
