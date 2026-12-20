import gc
import time
from ulab import numpy as np

# Normalización con referencia fija (basado en los datos de entrenamiento)
DB_MIN = -62.0       # Mismo valor usado en PyTorch
DB_MAX = 24.0        # Mismo valor usado en PyTorch
INV_DB_RANGE = 1.0 / (DB_MAX - DB_MIN)


def medir_memoria_libre():
    """
    Se mide la memoria que hay libre. 
    Fuerza la recolección de basura para medir la RAM contigua/libre real."""
    gc.collect()
    return gc.mem_free()


def cargar_wav_16bit(ruta_archivo):
    """
    Carga el WAV en RAM desde el archivo en flash.
    Libera inmediatamente los buffers temporales.
    """
    with open(ruta_archivo, "rb") as f:
        f.seek(44)
        raw_bytes = f.read()

    audio_int16 = np.frombuffer(raw_bytes, dtype=np.int16)
    del raw_bytes
    gc.collect()

    audio_float = np.array(audio_int16, dtype=np.float)
    del audio_int16
    gc.collect()

    audio_float /= 32768.0
    return audio_float


def cargar_filtros_mel(ruta_archivo, n_fft, num_mels):
    """
    Carga los filtros mel precalculados desde el archivo en flash.
    """
    num_bins = (n_fft // 2) + 1
    with open(ruta_archivo, "rb") as f:
        raw_bytes = f.read()
    fb = np.frombuffer(raw_bytes, dtype=np.float).reshape((num_bins, num_mels))
    gc.collect()
    return fb


def crear_ventana_hann(win_length):
    """
    Calcula la ventan Hahn periódica.
    """
    n = np.arange(win_length, dtype=np.float)
    return 0.5 - 0.5 * np.cos((2.0 * np.pi * n) / win_length)


def extraer_log_mel_streaming(audio, mel_fb_T, hann_win, hop_length=160, win_length=512, n_fft=512, amin=1e-10):
    """
    Calcula frame a frame el espectrograma log-mel normalizado en [0, 1].
    """
    # Padding reflejado equivalente a center=True en torchaudio
    pad_width = win_length // 2
    left = audio[pad_width:0:-1]
    right = audio[-2:-pad_width - 2:-1]
    audio_padded = np.concatenate((left, audio, right))

    # Liberar referencias temporales del padding
    del left, right
    gc.collect()

    # Calcular número de frames 
    frame_count = ((len(audio_padded) - win_length) // hop_length) + 1
    num_mels = mel_fb_T.shape[1]
    num_bins = (n_fft // 2) + 1
    
    # Reservar la matriz de salida
    mel_spec = np.zeros((frame_count, num_mels), dtype=np.float)
    
    # Se recorre el audio frame a frame 
    for i in range(frame_count):
        start = i * hop_length
        
        # Extraer frame y multiplicar por Hann
        frame = audio_padded[start : start + win_length] * hann_win

        # FFT y potencia (|X|^2 = Re^2 + Im^2)
        fft_res = np.fft.fft(frame)[:num_bins]
        r = np.real(fft_res)
        im = np.imag(fft_res)
        power_1d = (r * r) + (im * im)

        # Se multiplica la potencia por los filtros mel: (1, 257) x (257, 64) -> (64,)
        mel_spec[i] = np.dot(power_1d, mel_fb_T)

    # Liberar audio con padding antes de las operaciones finales
    del audio_padded
    gc.collect()

    # Conversión a decibelios
    mel_spec = np.maximum(mel_spec, amin)
    mel_spec = np.log10(mel_spec)
    mel_spec *= 10.0
    
    # Normalización con referencia fija
    mel_spec -= DB_MIN
    mel_spec *= INV_DB_RANGE 
    mel_spec = np.clip(mel_spec, 0.0, 1.0)

    return mel_spec


def guardar_espectrograma_csv(ruta_archivo, espectrograma):
    """
    Guarda el espectrograma en flash como texto CSV.
    Escribe el archivo fila por fila.
    """
    filas, _ = espectrograma.shape

    with open(ruta_archivo, "w") as f:
        for i in range(filas):
            # Formatea cada número de la fila con 6 decimales y los une con comas
            linea = ",".join("{:.6f}".format(float(val)) for val in espectrograma[i])
            f.write(linea + "\n")


# Configuración
SAMPLE_RATE = 16000
N_FFT = 512
WIN_LENGTH = 512
HOP_LENGTH = 160
NUM_MELS = 64

# Archivo de audio
archivo_audio = "captura_1.wav"
nombre = "captura_1"

# ---------------------------------------------------------
# 0. ESTADO INICIAL (antes de cargar nada)
# ---------------------------------------------------------
mem_inicial = medir_memoria_libre()


# ---------------------------------------------------------
# 1. CARGA DE RECURSOS ESTÁTICOS (Filtros mel + Ventana)
# ---------------------------------------------------------
t0 = time.ticks_ms()

# Cargar recursos estáticos una sola vez al inicio
mel_fb_T = cargar_filtros_mel("mel_filters.bin", n_fft=N_FFT, num_mels=NUM_MELS)
hann_win = crear_ventana_hann(WIN_LENGTH)

t_recursos = time.ticks_diff(time.ticks_ms(), t0)
mem_tras_recursos = medir_memoria_libre()


# ---------------------------------------------------------
# 2. LECTURA DEL ARCHIVO WAV (diferente en implementación final)
# ---------------------------------------------------------
t0 = time.ticks_ms()

# Cargar audio
audio = cargar_wav_16bit(archivo_audio)

t_wav = time.ticks_diff(time.ticks_ms(), t0)
mem_tras_wav = medir_memoria_libre()


# ---------------------------------------------------------
# 3. PROCESAMIENTO (Framing + FFT + Mel + dB + MinMax)
# ---------------------------------------------------------
t0 = time.ticks_ms()

# Creación del espectrograma
log_mel = extraer_log_mel_streaming(
    audio,
    mel_fb_T=mel_fb_T,
    hann_win=hann_win,
    hop_length=HOP_LENGTH,
    win_length=WIN_LENGTH,
    n_fft=N_FFT
)

# Transponer el espectograma si la red neuronal espera (num_mels, frame_count) como PyTorch:
log_mel_torch = log_mel.transpose()

t_proc = time.ticks_diff(time.ticks_ms(), t0)
mem_tras_proc = medir_memoria_libre()

# Liberar el audio original si ya no se necesita
del audio
gc.collect()
mem_final_disponible = medir_memoria_libre()

print("Espectrograma final:", log_mel_torch.shape)  # (64, 101)

# Se guarda el espectrograma en un archivo
guardar_espectrograma_csv(f"spec_ulab_{nombre}.csv", log_mel_torch)
print("CSV guardado.")

# ---------------------------------------------------------
# RESUMEN DE MÉTRICAS
# ---------------------------------------------------------
print("-" * 65)
print("Raspberry Pi Pico 2:")
print("  - RP2350A microcontroller with 4 MB flash.")
print("  - Dual Cortex-M33 or Hazard3 processors at up to 150 MHz.")
print("  - 520 kB multi-bank high performance SRAM.")
print("-" * 65)
print(f"RAM libre inicial: {mem_inicial} bytes ({mem_inicial / 1024:.2f} kB)")
print("-" * 65)
print(f"Carga recursos: {t_recursos} ms | RAM ocupada por filtros+ventana: {(mem_inicial - mem_tras_recursos)/ 1024:.2f} kB")
print(f"Lectura WAV:    {t_wav} ms | RAM ocupada por audio: {(mem_tras_recursos - mem_tras_wav)/ 1024:.2f} kB")
print(f"Procesamiento: {t_proc} ms | RAM ocupada por espectrograma: {(mem_tras_wav - mem_tras_proc)/ 1024:.2f} kB")
print("-" * 65)
print(f"Tiempo total pipeline completo: {t_recursos + t_wav + t_proc} ms")
print(f"RAM disponible: {mem_final_disponible} bytes ({mem_final_disponible / 1024:.2f} kB)")
print("-" * 65)
