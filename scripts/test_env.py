import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"

import tensorflow as tf
import tensorflow_quantum as tfq
import cirq

def main():
    print("========================================")
    print("=== VERIFICACIÓN DE VERSIONES ===")
    print("========================================")
    print(f"TensorFlow:\t\t{tf.__version__}")
    print(f"TensorFlow Quantum:\t{tfq.__version__}")
    print(f"Cirq:\t\t\t{cirq.__version__}")
    print("========================================\n")

    print("Generando circuito cuántico de prueba...")
    # Creamos un qubit
    q = cirq.GridQubit(0, 0)
    
    # Creamos un circuito con una compuerta X
    circuit = cirq.Circuit(
        cirq.X(q),
        cirq.measure(q, key='m')
    )
    
    print("\nCircuito:")
    print(circuit)
    
    print("\n¡Configuración completada con éxito!")

if __name__ == "__main__":
    main()
