import pandas as pd
import numpy as np
import os
import zipfile
import glob
from io import BytesIO

# --- Rutas Base ---
# Ajustamos para que DATA_DIR apunte a la carpeta 'data' en la raíz de tu proyecto, 
# ya que este script vivirá dentro de la carpeta 'scripts/'.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')

def clean_crypto_data(df, crypto_name):
    """Limpia y estandariza un DataFrame de datos de criptomonedas."""
    print(f"\n--- Limpiando datos para {crypto_name} ---")

    # Estandarizar nombres de columnas a minúsculas
    df.columns = [str(c).strip().lower() for c in df.columns]

    # --- Mapeo de alias para columnas comunes ---
    alias_map = {
        "timestamp": ["timestamp", "date", "time"],
        "open": ["open", "apertura"],
        "high": ["high", "max", "alto"],
        "low": ["low", "min", "bajo"],
        "close": ["close", "cierre", "price"],
        "basevolume": ["basevolume", "volume", "volumen"],
        "usdtvolume": ["usdtvolume", "quotevolume"]
    }

    # Renombrar columnas según el mapa de alias
    new_columns = {}
    for standard_name, aliases in alias_map.items():
        for alias in aliases:
            if alias in df.columns:
                new_columns[alias] = standard_name
                break
    df.rename(columns=new_columns, inplace=True)

    # --- Conversión y Limpieza ---
    # Timestamp
    if 'timestamp' in df.columns:
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='s', errors='coerce')
        df.dropna(subset=['timestamp'], inplace=True)
        df.drop_duplicates(subset=['timestamp'], inplace=True)
        df.set_index('timestamp', inplace=True)
    else:
        raise ValueError(f"No se encontró una columna de timestamp en los datos de {crypto_name}")

    # Columnas numéricas
    numeric_cols = ['open', 'high', 'low', 'close', 'basevolume', 'usdtvolume']
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
            df.loc[df[col] < 0, col] = np.nan # No permitir valores negativos

    # Eliminar filas donde las columnas de precios son nulas
    df.dropna(subset=['open', 'high', 'low', 'close'], inplace=True)
    
    print(f"Limpieza para {crypto_name} completada. {len(df)} registros procesados.")
    return df

def process_source_directory(source_path, crypto_name):
    """
    Procesa todos los archivos .zip en un directorio,
    los limpia, y devuelve un único DataFrame para esa criptomoneda.
    """
    print(f"\n{'='*20} Iniciando proceso para: {crypto_name.upper()} {'='*20}")
    
    zip_files = glob.glob(os.path.join(source_path, '*.zip'))
    if not zip_files:
        print(f"No se encontraron archivos .zip en {source_path}")
        return None

    all_dfs = []
    for zip_path in zip_files:
        try:
            with zipfile.ZipFile(zip_path, 'r') as z:
                # Buscar archivo .xlsx o .csv dentro del zip
                file_in_zip = next((f for f in z.namelist() if f.endswith(('.xlsx', '.csv'))), None)
                
                if file_in_zip:
                    with z.open(file_in_zip) as f:
                        content = f.read()
                        if file_in_zip.endswith('.xlsx'):
                            df = pd.read_excel(BytesIO(content), engine='openpyxl')
                        else:
                            df = pd.read_csv(BytesIO(content), sep=None, engine='python') # Autodetectar separador
                        
                        all_dfs.append(df)
                else:
                    print(f"No se encontró archivo .xlsx o .csv en {zip_path}")
        except Exception as e:
            print(f"Error procesando {zip_path}: {e}")

    if not all_dfs:
        print(f"No se pudo leer ningún dato para {crypto_name}.")
        return None

    # Concatenar y limpiar
    full_df = pd.concat(all_dfs, ignore_index=True)
    cleaned_df = clean_crypto_data(full_df, crypto_name)

    # Añadir prefijo a las columnas para evitar conflictos al unir
    prefix = f"{crypto_name.lower()}_"
    cleaned_df = cleaned_df.add_prefix(prefix)
    
    return cleaned_df

def main():
    """
    Función principal para procesar Bitcoin y Ethereum,
    unirlos y guardar el resultado.
    """
    # Crear carpetas si no existen
    os.makedirs(os.path.join(DATA_DIR, 'Bitcoin'), exist_ok=True)
    os.makedirs(os.path.join(DATA_DIR, 'Ethereum'), exist_ok=True)

    # --- Procesar cada criptomoneda ---
    btc_path = os.path.join(DATA_DIR, 'Bitcoin')
    eth_path = os.path.join(DATA_DIR, 'Ethereum')

    df_btc = process_source_directory(btc_path, 'btc')
    df_eth = process_source_directory(eth_path, 'eth')

    if df_btc is None or df_eth is None:
        print("\nNo se pudieron procesar los datos de una o ambas criptomonedas.")
        print("Por favor, asegúrate de colocar los archivos .zip dentro de:")
        print(f" - {btc_path}")
        print(f" - {eth_path}")
        return

    # --- Unir los DataFrames ---
    print("\n--- Uniendo DataFrames de Bitcoin y Ethereum ---")
    df_merged = pd.merge(df_btc, df_eth, on='timestamp', how='outer')
    
    # Ordenar por fecha
    df_merged.sort_index(inplace=True)

    # Rellenar valores faltantes (ffill/bfill es el estándar moderno en Pandas en lugar de fillna(method=))
    df_merged.ffill(inplace=True)
    df_merged.bfill(inplace=True)

    print(f"Total de registros después de unir y limpiar: {len(df_merged)}")
    
    # --- Guardar el archivo final ---
    output_filename = 'datos_btc_eth_unificados.csv'
    output_path = os.path.join(DATA_DIR, output_filename)
    
    df_merged.to_csv(output_path)
    
    print(f"\n{'='*20} ¡Proceso completado! {'='*20}")
    print(f"Archivo unificado guardado en: {output_path}")
    print("\nPrimeras 5 filas del archivo final:")
    print(df_merged.head())

if __name__ == "__main__":
    main()
