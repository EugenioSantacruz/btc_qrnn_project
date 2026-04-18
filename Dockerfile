# Usar la imagen oficial de Python 3.10 (ligera)
FROM python:3.10-slim

# Instalar dependencias del sistema operativo que puedan requerir las librerías de C++ internamente
RUN apt-get update && apt-get install -y \
    build-essential \
    git \
    && rm -rf /var/lib/apt/lists/*

# Establecer el directorio de trabajo dentro del contenedor
WORKDIR /app

# CONFIGURACIÓN CRÍTICA PARA QML: Forzar Keras Legacy para compatibilidad con TensorFlow Quantum
ENV TF_USE_LEGACY_KERAS="1"

# Copiar el archivo de dependencias primero para optimizar la caché de Docker
COPY requirements.txt .

# Actualizar pip e instalar todas las dependencias
# (Al instalar tensorflow[and-cuda], la imagen también estará lista para detectar GPU 
# si Docker se ejecuta con NVIDIA Container Toolkit).
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copiar el resto de los archivos del proyecto al contenedor
COPY . .

# Comando por defecto a ejecutar cuando levantes el contenedor (ejemplo: test_env.py)
CMD ["python", "scripts/test_env.py"]
