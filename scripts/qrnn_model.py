import cirq
import sympy
import tensorflow as tf
import tensorflow_quantum as tfq

class PureQRNNBuilder:
    """
    Construye una Arquitectura de Red Neuronal Cuántica Recurrente Pura.
    En QML Puro, la recurrencia se implementa "desenrollando" la secuencia en el tiempo
    a través de un único circuito profundo, para evitar colapsar la onda con mediciones intermedias.
    """
    def __init__(self, sequence_length=4, n_features=3, n_hidden_qubits=2):
        self.seq_len = sequence_length
        self.n_features = n_features
        self.n_hidden = n_hidden_qubits
        
        # 1. Definición de Qubits (El Hardware)
        self.data_qubits = [cirq.GridQubit(0, i) for i in range(self.n_features)]
        self.hidden_qubits = [cirq.GridQubit(1, i) for i in range(self.n_hidden)]
        self.all_qubits = self.data_qubits + self.hidden_qubits
        
        # 2. Variables para TensorFlow Quantum
        self.circuit, self.data_symbols, self.weight_symbols = self._build_unrolled_circuit()
        self.observable = [cirq.Z(self.hidden_qubits[-1])] # El observable a medir al final

    def _build_unrolled_circuit(self):
        circuit = cirq.Circuit()
        data_symbols = []
        weight_symbols = []
        
        # Contador para nombres únicos de pesos entrenables
        weight_count = 0
        
        # Desenrollamos la recurrencia en el tiempo
        for t in range(self.seq_len):
            # A) DATA ENCODING (Codificación de los datos de Input en el paso de tiempo t)
            step_data_syms = []
            for i, qubit in enumerate(self.data_qubits):
                # Símbolo para el dato X_{t, i}
                sym = sympy.Symbol(f'x_t{t}_{i}')
                step_data_syms.append(sym)
                # Codificamos el valor continuo como un ángulo de rotación RX
                circuit.append(cirq.rx(sym)(qubit))
            data_symbols.extend(step_data_syms)
            
            # B) ANSATZ Y RECURRENCIA (PQC Evolutivo)
            # Entrelazar los nuevos datos con el "Estado Oculto" (memoria pasada)
            for i in range(len(self.data_qubits)):
                for j in range(len(self.hidden_qubits)):
                    circuit.append(cirq.CNOT(self.data_qubits[i], self.hidden_qubits[j]))
            
            # Capa Parametrizada (Pesos de la Red) para todos los Qubits
            for q in self.all_qubits:
                # Rotación en Y (Entrenable)
                w_y = sympy.Symbol(f'w_{weight_count}')
                circuit.append(cirq.ry(w_y)(q))
                weight_symbols.append(w_y)
                weight_count += 1
                
                # Rotación en Z (Entrenable)
                w_z = sympy.Symbol(f'w_{weight_count}')
                circuit.append(cirq.rz(w_z)(q))
                weight_symbols.append(w_z)
                weight_count += 1

        return circuit, data_symbols, weight_symbols

    def build_keras_model(self):
        """
        Envuelve el circuito cuántico en un modelo de Keras que TensorFlow puede entrenar.
        """
        # Entrada clásica: tensor con shape (batch_size, sequence_length * n_features)
        input_tensor = tf.keras.Input(shape=(self.seq_len * self.n_features,), dtype=tf.float32, name='classical_input')
        
        # Capa PQC pura de TensorFlow Quantum
        # Recibe tensores y mapea columnas a los 'data_symbols' y optimiza internamente los 'weight_symbols'
        quantum_layer = tfq.layers.ControlledPQC(
            model_circuit=self.circuit,
            operators=self.observable
        )
        
        # Conectamos las entradas al circuito
        expectation_output = quantum_layer([input_tensor, input_tensor]) # En ControlledPQC se envían tanto inputs de datos como init, adaptaremos para PQC standard
        
        # NOTA: Para red pura, usaremos tfq.layers.PQC si los pesos son internos del circuito.
        # Reescribimos la instancia
        model = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(self.seq_len * self.n_features,), dtype=tf.float32),
            tfq.layers.PQC(self.circuit, self.observable)
        ])
        
        return model

# Verificación de la Arquitectura
if __name__ == "__main__":
    builder = PureQRNNBuilder(sequence_length=4, n_features=3, n_hidden_qubits=2)
    print("=== ARQUITECTURA QRNN PURA ===")
    print(f"Qubits Totales Sensoreados: {len(builder.all_qubits)}")
    print(f"Parámetros Entrenables (Pesos): {len(builder.weight_symbols)}")
    print(f"Variables de Entrada de Datos: {len(builder.data_symbols)}")
    print("\nVisualización del Circuito Cuántico:")
    print(builder.circuit)
    
    # Keras Model
    keras_model = builder.build_keras_model()
    print("\nResumen del Modelo en TF-Keras:")
    keras_model.summary()
