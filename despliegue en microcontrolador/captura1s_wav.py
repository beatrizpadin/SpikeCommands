import gc
import struct
from machine import I2S, Pin
from ulab import numpy as np
from ulab import scipy as usignal


# =========================================================
# 0. CONSTANTES
# =========================================================
SAMPLE_RATE = 16000
BLOQUE_BYTES = 4096

bloque_i2s = bytearray(BLOQUE_BYTES)
audio_1s = np.zeros(SAMPLE_RATE, dtype=np.float)

I2S_ID = 0
SCK_PIN = 10
WS_PIN = 11
SD_PIN = 12

# Coeficientes SOS IIR (100 Hz) de 1er orden (fs = 16 kHz)
HP_SOS_100HZ = np.array([[0.9807, -0.9807, 0.0, 1.0, -0.9615, 0.0]], dtype=np.float)

# Ganancia del micrófono (para igualar con los audios de entrenamiento)
GANANCIA_MIC = 4.3



# =========================================================
# 1. FUNCIONES DE GRABACIÓN Y EXPORTACIÓN WAV
# =========================================================
def grabar_un_segundo_crudo(audio_in, destino_audio, bloque_buf):
    """
    Graba 1 segundo (16 000 muestras) leyendo bloques de 4 KB desde I2S
    y volcándolos normalizados en [-1, 1] dentro de 'destino_audio'.
    """
    total_muestras = len(destino_audio)
    muestras_por_bloque = len(bloque_buf) // 4
    idx = 0

    while idx < total_muestras:
        audio_in.readinto(bloque_buf)
        raw16 = np.frombuffer(bloque_buf, dtype=np.int16)
        # Se aplica el escalado de entrada con ganancia
        chunk_float = raw16[1::2] * (GANANCIA_MIC / 16384.0)

        restantes = total_muestras - idx
        if restantes >= muestras_por_bloque:
            destino_audio[idx : idx + muestras_por_bloque] = chunk_float
            idx += muestras_por_bloque
        else:
            destino_audio[idx : total_muestras] = chunk_float[:restantes]
            idx = total_muestras

    destino_audio[:] = np.clip(destino_audio, -1.0, 1.0)
    gc.collect()


def guardar_wav_16bit(ruta_archivo, audio_float, sample_rate=16000, hp_sos=True, tam_bloque=1000):
    """
    Guarda 'audio_float' en un archivo WAV PCM de 16 bits mono sin modificar
    el array original. Si se pasa 'hp_sos=True', aplica el filtro paso alto por
    bloques con estado 'zi' al vuelo antes de escribir cada tramo en Flash.
    """
    num_muestras = len(audio_float)
    num_canales = 1
    bits_por_muestra = 16
    byte_rate = sample_rate * num_canales * (bits_por_muestra // 8)
    block_align = num_canales * (bits_por_muestra // 8)
    data_size = num_muestras * block_align
    riff_size = 36 + data_size

    encabezado_wav = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        riff_size,
        b"WAVE",
        b"fmt ",
        16,
        1,
        num_canales,
        sample_rate,
        byte_rate,
        block_align,
        bits_por_muestra,
        b"data",
        data_size
    )

    zi = np.zeros((1, 2), dtype=np.float) if hp_sos else None

    with open(ruta_archivo, "wb") as f:
        f.write(encabezado_wav)
        for inicio in range(0, num_muestras, tam_bloque):
            fin = min(inicio + tam_bloque, num_muestras)
            bloque = audio_float[inicio:fin]

            if hp_sos:
                bloque, zi = usignal.signal.sosfilt(HP_SOS_100HZ, bloque, zi=zi)

            escalado = np.clip(bloque * 32767.0, -32768.0, 32767.0)
            pcm16 = np.array(escalado, dtype=np.int16)
            f.write(pcm16.tobytes())

    gc.collect()


# =========================================================
# 2. GRABAR Y GUARDAR
# =========================================================
audio_in = I2S(
    I2S_ID,
    sck=Pin(SCK_PIN),
    ws=Pin(WS_PIN),
    sd=Pin(SD_PIN, Pin.IN, Pin.PULL_DOWN),
    mode=I2S.RX,
    bits=32,
    format=I2S.MONO,
    rate=SAMPLE_RATE,
    ibuf=BLOQUE_BYTES
)

i2s_activo = True

try:
    # Estabilización inicial del micrófono INMP441 (~2,05 s)
    print("Estabilizando micrófono (2 s)...")
    for _ in range(32):
        audio_in.readinto(bloque_i2s)

    # Grabar 1 segundo (crudo en audio_1s) y cerrar I2S
    print("Habla ahora (grabando 1 s)...")
    grabar_un_segundo_crudo(audio_in, audio_1s, bloque_i2s)
    audio_in.deinit()
    i2s_activo = False
    print("Grabación completada.")

    # Guardar archivo wav en flash
    i = 1
    nombre = f"captura_{i}.wav"
    guardar_wav_16bit(f"{nombre}", audio_1s, sample_rate=SAMPLE_RATE, hp_sos=True)
    print(f"Guardado '{nombre}'")


finally:
    if i2s_activo:
        audio_in.deinit()
