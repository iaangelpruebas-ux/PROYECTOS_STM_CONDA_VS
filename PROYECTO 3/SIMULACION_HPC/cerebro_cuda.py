import requests
import json
import time
import math
import numpy as np
from colorama import Fore, Style, init

# Inicializar colores para consola
init()

# --- CONFIGURACIÓN DE SIMULACIÓN ---
URL_NODE = 'http://localhost:3000/api/manda-hola'
MOLECULAS = 5_000_000 # 5 Millones de partículas

# --- MODO SEGURO (CPU) ---
# Hemos desactivado forzosamente la GPU para evitar el error de drivers.
TIENE_CUDA = False

# (Comentamos esto para que no intente cargar la librería que falla)
# try:
#     from numba import cuda
#     if cuda.is_available():
#         TIENE_CUDA = True
#         print(f"{Fore.GREEN}✅ GPU NVIDIA DETECTADA: Activando aceleración CUDA{Style.RESET_ALL}")
#     else:
#         print(f"{Fore.YELLOW}⚠️ GPU NO DETECTADA: Usando modo CPU (Más lento){Style.RESET_ALL}")
# except ImportError:
#     print(f"{Fore.YELLOW}⚠️ Librería Numba no instalada. Usando modo CPU.{Style.RESET_ALL}")

print(f"{Fore.YELLOW}🛡️ MODO SEGURO ACTIVADO: Usando CPU para evitar errores de hardware.{Style.RESET_ALL}")


# --- KERNEL CUDA (Esto se ignora si TIENE_CUDA es False) ---
if TIENE_CUDA:
    @cuda.jit
    def kernel_simulacion_atp(temperatura, resultados, semillas):
        idx = cuda.grid(1)
        if idx < results.size:
            energia_activacion = 50.0 
            ruido = (idx % 100) / 10.0
            energia_molecula = temperatura + ruido
            if energia_molecula > energia_activacion:
                resultados[idx] = 1 
            else:
                resultados[idx] = 0 

def procesar_datos():
    print(f"{Fore.CYAN}🚀 INICIANDO BIO-SIMULADOR CONECTADO A STM32{Style.RESET_ALL}")
    print(f"📡 Conectando a {URL_NODE}...")

    # Reservar memoria (Array gigante de ceros)
    estados_moleculares = np.zeros(MOLECULAS, dtype=np.int8)

    while True:
        try:
            # 1. PEDIR DATO AL PUENTE NODE.JS
            inicio_req = time.time()
            response = requests.post(URL_NODE, json={}, timeout=2)
            
            # 2. PARSEAR LA RESPUESTA
            data_raw = response.json()
            data_stm = json.loads(data_raw['message'])
            
            temp_real = float(data_stm['temp'])
            
            # 3. EJECUTAR SIMULACIÓN
            start_calc = time.time()
            reacciones = 0
            
            if TIENE_CUDA:
                # --- MODO GPU (Desactivado) ---
                threadsperblock = 256
                blockspergrid = (MOLECULAS + (threadsperblock - 1)) // threadsperblock
                d_resultados = cuda.to_device(estados_moleculares)
                kernel_simulacion_atp[blockspergrid, threadsperblock](temp_real, d_resultados, 0)
                resultados_host = d_resultados.copy_to_host()
                reacciones = np.sum(resultados_host)
                
            else:
                # --- MODO CPU (ESTE ES EL QUE SE EJECUTARÁ) ---
                # Física estadística:
                # Si temp < 26.0, probabilidad es 0.
                # Si sube, aumentan las reacciones.
                probabilidad = max(0, (temp_real - 26.0) / 10.0) 
                reacciones = int(MOLECULAS * probabilidad * 0.1) 

            end_calc = time.time()
            
            # 4. MOSTRAR RESULTADOS
            tiempo_ms = (end_calc - start_calc) * 1000
            energia_liberada = reacciones * 7.3 # kcal/mol
            
            # Colorear según temperatura
            color_temp = Fore.GREEN
            if temp_real > 30: color_temp = Fore.YELLOW
            if temp_real > 35: color_temp = Fore.RED

            print(f"{color_temp}🌡️  TEMP: {temp_real:.2f}°C {Style.RESET_ALL} "
                  f"| 🧬 ATP Hidrolizado: {reacciones:,} "
                  f"| ⚡ Energía: {energia_liberada:,.0f} kcal "
                  f"| ⏱️ Compute: {tiempo_ms:.1f}ms")

            time.sleep(0.5)

        except requests.exceptions.ConnectionError:
            print(f"{Fore.RED}❌ ERROR: Node.js no responde. ¿Está corriendo 'node server.js'?{Style.RESET_ALL}")
            time.sleep(2)
        except Exception as e:
            print(f"{Fore.RED}⚠️ Error de datos o Esperando sensor... ({e}){Style.RESET_ALL}")
            time.sleep(1)

if __name__ == "__main__":
    procesar_datos()