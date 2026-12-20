# El archivo de audio debe tener una duración de 1 s
# Se usa norm fija

import gc
import struct
from ulab import numpy as np

# Normalización con referencia fija (basado en los datos de entrenamiento)
DB_MIN = -62.0       # Mismo valor usado en PyTorch
DB_MAX = 24.0        # Mismo valor usado en PyTorch
INV_DB_RANGE = 1.0 / (DB_MAX - DB_MIN)


# =========================================================
# 1. CLASES DE SALIDA DEL MODELO (15 CLASES)
# =========================================================
CLASES = [
    "zero", "one", "two", "three", "four",
    "five", "six", "seven", "eight", "nine",
    "yes", "no", "go", "unknown", "silence"
]


# =========================================================
# 2. CARGA DE AUDIO Y RECURSOS ESTÁTICOS
# =========================================================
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
    Calcula la ventana Hann periódica.
    """
    n = np.arange(win_length, dtype=np.float)
    return 0.5 - 0.5 * np.cos((2.0 * np.pi * n) / win_length)


# =========================================================
# 3. EXTRACCIÓN DEL ESPECTROGRAMA LOG-MEL (101x64)
# =========================================================
def extraer_log_mel_streaming(audio, mel_fb_T, hann_win, hop_length=160, win_length=512, n_fft=512, amin=1e-10):
    """
    Calcula frame a frame el espectrograma log-mel normalizado en [0, 1].
    """
    # Padding reflejado equivalente a center=True en torchaudio
    pad_width = win_length // 2
    left = audio[pad_width:0:-1]
    right = audio[-2:-pad_width - 2:-1]
    audio_padded = np.concatenate((left, audio, right))

    del left, right
    gc.collect()

    frame_count = ((len(audio_padded) - win_length) // hop_length) + 1
    num_mels = mel_fb_T.shape[1]
    num_bins = (n_fft // 2) + 1

    mel_spec = np.zeros((frame_count, num_mels), dtype=np.float)

    for i in range(frame_count):
        start = i * hop_length
        frame = audio_padded[start : start + win_length] * hann_win

        fft_res = np.fft.fft(frame)[:num_bins]
        r = np.real(fft_res)
        im = np.imag(fft_res)
        power_1d = (r * r) + (im * im)

        mel_spec[i] = np.dot(power_1d, mel_fb_T)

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


# =========================================================
# 4. INFERENCIA DE AudioSNN EN MICROPYTHON + ULAB
# =========================================================
class AudioSNNPico:
    def __init__(self, ruta_pesos="snn_weights.bin", n_mels=64):
        self.n_mels = n_mels

        with open(ruta_pesos, "rb") as f:
            raw = f.read()

        # 1. Leer encabezado: 4 enteros uint16 little-endian (8 bytes)
        self.k_steps, self.hidden, self.bins, self.n_classes = struct.unpack("<HHHH", raw[:8])
        offset = 8

        # 2. Leer fc1.weight (hidden, n_mels) y transponer a (n_mels, hidden)
        n_bytes_fc1 = self.hidden * self.n_mels * 4
        fc1_w = np.frombuffer(raw[offset:offset + n_bytes_fc1], dtype=np.float).reshape(
            (self.hidden, self.n_mels)
        )
        self.w1_T = fc1_w.transpose().copy()
        offset += n_bytes_fc1

        # 3. Leer fc2.weight (n_classes, bins * hidden) y transponer a (bins * hidden, n_classes)
        n_bytes_fc2 = self.n_classes * (self.bins * self.hidden) * 4
        fc2_w = np.frombuffer(raw[offset:offset + n_bytes_fc2], dtype=np.float).reshape(
            (self.n_classes, self.bins * self.hidden)
        )
        self.w2_T = fc2_w.transpose().copy()

        # Pre-trocear w2_T en 'bins' bloques de (hidden, n_classes)
        self.w2_bloques = [
            self.w2_T[b * self.hidden : (b + 1) * self.hidden].copy()
            for b in range(self.bins)
        ]

        # Hiperparámetros fijos del modelo entrenado
        self.beta1 = 0.99
        self.beta2 = 0.95
        self.umbral = 0.5
        self.enc_threshold = 0.1

        # Búferes preasignados
        self.mem1 = np.zeros(self.hidden, dtype=np.float)
        self.spk1 = np.zeros(self.hidden, dtype=np.float)
        self.spk1_prev = np.zeros(self.hidden, dtype=np.float)
        self.mem2 = np.zeros(self.n_classes, dtype=np.float)
        self.spk2 = np.zeros(self.n_classes, dtype=np.float)
        self.spk2_prev = np.zeros(self.n_classes, dtype=np.float)
        self.output_counts = np.zeros(self.n_classes, dtype=np.float)
        self.k_indices = np.arange(self.k_steps, dtype=np.float)

        del raw, fc1_w, fc2_w
        gc.collect()

    def predecir(self, espectrograma_64x101):
        """
        Ejecuta encode_batch + forward de AudioSNN sobre el espectrograma (64, 101).
        Devuelve (indice_clase_ganadora, array_output_counts).
        """
        frames = espectrograma_64x101.transpose()
        num_frames = frames.shape[0]
        inv_denom = 1.0 / (1.0 - self.enc_threshold)
        k_max = float(self.k_steps - 1)

        # Reiniciar estados de membrana y conteo de impulsos
        self.mem1[:] = 0.0
        self.spk1[:] = 0.0
        self.spk1_prev[:] = 0.0
        self.mem2[:] = 0.0
        self.spk2[:] = 0.0
        self.spk2_prev[:] = 0.0
        self.output_counts[:] = 0.0

        # Referencias locales para evitar búsquedas de atributos (self.) 808 veces
        beta1 = self.beta1
        beta2 = self.beta2
        umbral = self.umbral
        w1_T = self.w1_T
        w2_bloques = self.w2_bloques
        k_indices = self.k_indices
        mem1 = self.mem1
        spk1 = self.spk1
        spk1_prev = self.spk1_prev
        mem2 = self.mem2
        spk2 = self.spk2
        spk2_prev = self.spk2_prev
        output_counts = self.output_counts
        bins = self.bins
        k_steps = self.k_steps
        enc_threshold = self.enc_threshold

        for frame_idx in range(num_frames):
            vals = np.clip(frames[frame_idx], 0.0, 1.0)
            active = vals > enc_threshold

            strength = np.clip((vals - enc_threshold) * inv_denom, 0.0, 1.0)
            spike_times = np.around((1.0 - strength) * k_max)

            current_bin = min((frame_idx * bins) // num_frames, bins - 1)
            w2_actual = w2_bloques[current_bin]

            for k in range(k_steps):
                x_t = np.array(active & (spike_times == k_indices[k]), dtype=np.float)

                # Capa 1: LIF con reset_delay=True
                cur1 = np.dot(x_t, w1_T)
                mem1 = (mem1 * beta1) + cur1 - (spk1_prev * umbral)
                spk1 = np.array(mem1 > umbral, dtype=np.float)
                spk1_prev = spk1

                # Capa 2: LIF con reset_delay=True
                cur2 = np.dot(spk1, w2_actual)
                mem2 = (mem2 * beta2) + cur2 - (spk2_prev * umbral)
                spk2 = np.array(mem2 > umbral, dtype=np.float)
                spk2_prev = spk2

                output_counts += spk2

        self.output_counts[:] = output_counts
        clase_idx = int(np.argmax(output_counts))
        return clase_idx, output_counts


# =========================================================
# 5. EJECUCIÓN SOBRE ARCHIVO WAV EN FLASH
# =========================================================
SAMPLE_RATE = 16000
N_FFT = 512
WIN_LENGTH = 512
HOP_LENGTH = 160
NUM_MELS = 64


#archivo_audio = "three_01_439c84f4.wav"
archivo_audio = "four_02_6a27a9bf.wav"

# 1. Cargar recursos estáticos y pesos del modelo
mel_fb_T = cargar_filtros_mel("mel_filters.bin", n_fft=N_FFT, num_mels=NUM_MELS)
hann_win = crear_ventana_hann(WIN_LENGTH)
modelo_snn = AudioSNNPico("snn_weights.bin", n_mels=NUM_MELS)

# 2. Cargar WAV y extraer espectrograma (64, 101)
audio = cargar_wav_16bit(archivo_audio)
log_mel = extraer_log_mel_streaming(
    audio,
    mel_fb_T=mel_fb_T,
    hann_win=hann_win,
    hop_length=HOP_LENGTH,
    win_length=WIN_LENGTH,
    n_fft=N_FFT
)
log_mel_torch = log_mel.transpose()
del audio, log_mel
gc.collect()


# 3. Ejecutar inferencia SNN
idx, conteos = modelo_snn.predecir(log_mel_torch)

clase_predicha = CLASES[idx]
top_spikes = int(conteos[idx])
total_spikes = int(np.sum(conteos))

conteos_lista = [int(conteos[i]) for i in range(len(CLASES))]
print(f"Archivo: {archivo_audio} -> Pred: {clase_predicha} (Spike ganadora: {top_spikes} / Total: {total_spikes})")
print("Conteos por clase:", conteos_lista)
