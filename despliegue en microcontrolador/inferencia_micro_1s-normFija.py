import gc
import struct
import time
from machine import I2S, Pin
from ulab import numpy as np
from ulab import scipy as usignal


# Normalización con referencia fija (basado en los datos de entrenamiento)
DB_MIN = -62.0       # Mismo valor usado en PyTorch
DB_MAX = 24.0        # Mismo valor usado en PyTorch
INV_DB_RANGE = 1.0 / (DB_MAX - DB_MIN)

# Ganancia del micrófono (para igualar con los audios de entrenamiento)
GANANCIA_MIC = 4.3


# =========================================================
# 1. CLASES DE SALIDA DEL MODELO (15 CLASES)
# =========================================================
CLASES = [
    "zero", "one", "two", "three", "four",
    "five", "six", "seven", "eight", "nine",
    "yes", "no", "go", "unknown", "silence"
]


# =========================================================
# 2. UTILIDADES DE RECURSOS ESTÁTICOS Y PREPROCESAMIENTO
# =========================================================
def cargar_filtros_mel(ruta_archivo, n_fft, num_mels):
    num_bins = (n_fft // 2) + 1
    with open(ruta_archivo, "rb") as f:
        raw_bytes = f.read()
    fb = np.frombuffer(raw_bytes, dtype=np.float).reshape((num_bins, num_mels))
    gc.collect()
    return fb


def crear_ventana_hann(win_length):
    n = np.arange(win_length, dtype=np.float)
    return 0.5 - 0.5 * np.cos((2.0 * np.pi * n) / win_length)


def grabar_un_segundo(audio_in, sample_rate=16000, aplicar_hp=True):
    """
    Graba exactamente 1 segundo (16 000 muestras de 32 bits = 64 KB)
    desde el micrófono I2S, aplica filtro paso alto y normaliza a [-1, 1].
    """
    total_bytes = sample_rate * 4  # 16 000 muestras * 4 bytes/muestra = 64 000 bytes
    raw_buffer = bytearray(total_bytes)
    mv = memoryview(raw_buffer)

    # Lectura bloqueante hasta completar 1 segundo exacto
    bytes_leidos = 0
    while bytes_leidos < total_bytes:
        n = audio_in.readinto(mv[bytes_leidos:])
        if n:
            bytes_leidos += n

    # Extraer los 16 bits superiores de cada palabra de 32 bits (formato INMP441)
    raw16 = np.frombuffer(raw_buffer, dtype=np.int16)
    # Se aplica el escalado de entrada en la captura
    audio_float = raw16[1::2] * (GANANCIA_MIC / 16384.0)

    
    del raw_buffer, mv, raw16
    gc.collect()

    if aplicar_hp:
        # Filtro de 100 Hz
        hp_sos = np.array([[0.9807, -0.9807, 0.0, 1.0, -0.9615, 0.0]], dtype=np.float)
        audio_float = usignal.signal.sosfilt(hp_sos, audio_float)

    audio_float = np.clip(audio_float, -1.0, 1.0)
    return audio_float


def extraer_espectrograma_1s(audio, mel_fb_T, hann_win, hop_length=160, win_length=512, n_fft=512, amin=1e-10):
    """
    Calcula el espectrograma log-mel normalizado (64, 101) con padding reflejado
    equivalente a center=True en PyTorch/torchaudio y con normalización
    de referencia fija idéntica a la usada en entrenamiento sobre SpeechCommands.
    """
    pad_width = win_length // 2
    left = audio[pad_width:0:-1]
    right = audio[-2:-pad_width - 2:-1]
    audio_padded = np.concatenate((left, audio, right))

    del left, right
    gc.collect()

    frame_count = ((len(audio_padded) - win_length) // hop_length) + 1  # 101 frames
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

    # Conversión a dB
    mel_spec = np.maximum(mel_spec, amin)
    mel_spec = np.log10(mel_spec)
    mel_spec *= 10.0
        
    # Normalización con referencia fija
    mel_spec -= DB_MIN 
    mel_spec *= INV_DB_RANGE 
    mel_spec = np.clip(mel_spec, 0.0, 1.0)

    return mel_spec.transpose()  # Forma (64, 101)


# =========================================================
# 3. INFERENCIA DE AudioSNN EN MICROPYTHON + ULAB
# =========================================================
class AudioSNNPico:
    def __init__(self, ruta_pesos="snn_weights.bin", n_mels=64):
        self.n_mels = n_mels

        with open(ruta_pesos, "rb") as f:
            raw = f.read()

        self.k_steps, self.hidden, self.bins, self.n_classes = struct.unpack("<HHHH", raw[:8])
        offset = 8

        n_bytes_fc1 = self.hidden * self.n_mels * 4
        fc1_w = np.frombuffer(raw[offset:offset + n_bytes_fc1], dtype=np.float).reshape(
            (self.hidden, self.n_mels)
        )
        self.w1_T = fc1_w.transpose().copy()
        offset += n_bytes_fc1

        n_bytes_fc2 = self.n_classes * (self.bins * self.hidden) * 4
        fc2_w = np.frombuffer(raw[offset:offset + n_bytes_fc2], dtype=np.float).reshape(
            (self.n_classes, self.bins * self.hidden)
        )
        self.w2_T = fc2_w.transpose().copy()

        self.w2_bloques = [
            self.w2_T[b * self.hidden : (b + 1) * self.hidden].copy()
            for b in range(self.bins)
        ]

        self.beta1 = 0.99
        self.beta2 = 0.95
        self.umbral = 0.5
        self.enc_threshold = 0.25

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
        frames = espectrograma_64x101.transpose()
        num_frames = frames.shape[0]
        inv_denom = 1.0 / (1.0 - self.enc_threshold)
        k_max = float(self.k_steps - 1)

        self.mem1[:] = 0.0
        self.spk1[:] = 0.0
        self.spk1_prev[:] = 0.0
        self.mem2[:] = 0.0
        self.spk2[:] = 0.0
        self.spk2_prev[:] = 0.0
        self.output_counts[:] = 0.0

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
# 4. EJECUCIÓN DE 1 SEGUNDO
# =========================================================
SAMPLE_RATE = 16000
N_FFT = 512
WIN_LENGTH = 512
HOP_LENGTH = 160
NUM_MELS = 64

I2S_ID = 0
SCK_PIN = 10
WS_PIN = 11
SD_PIN = 12

# Cargar recursos estáticos y modelo SNN
mel_fb_T = cargar_filtros_mel("mel_filters.bin", n_fft=N_FFT, num_mels=NUM_MELS)
hann_win = crear_ventana_hann(WIN_LENGTH)
modelo_snn = AudioSNNPico("snn_weights.bin", n_mels=NUM_MELS)

audio_in = I2S(
    I2S_ID,
    sck=Pin(SCK_PIN),
    ws=Pin(WS_PIN),
    sd=Pin(SD_PIN, Pin.IN, Pin.PULL_DOWN),
    mode=I2S.RX,
    bits=32,
    format=I2S.MONO,
    rate=SAMPLE_RATE,
    ibuf=4096
)

try:
    # 1. Estabilización inicial del micrófono INMP441 (2 s)
    # 32 x 4.096 bytes = 1024 muestras = 2,05 s
    print("Estabilizando micrófono (2 s)...")
    dummy = bytearray(4096)
    for _ in range(32): 
        audio_in.readinto(dummy)
    del dummy
    gc.collect()

    # 2. Grabar 1 segundo exacto
    print("Habla ahora (grabando 1 s)...")
    audio_1s = grabar_un_segundo(audio_in, sample_rate=SAMPLE_RATE, aplicar_hp=True)
    print("Grabación completada. Procesando...")

    # 3. Extraer espectrograma (64, 101)
    t0_spec = time.ticks_ms()
    espectrograma = extraer_espectrograma_1s(
        audio_1s,
        mel_fb_T=mel_fb_T,
        hann_win=hann_win,
        hop_length=HOP_LENGTH,
        win_length=WIN_LENGTH,
        n_fft=N_FFT
    )
    
    # Diagnóstico micro
    umbral = 0.25
    rms = float(np.sqrt(np.mean(audio_1s * audio_1s)))
    pico = float(np.max(abs(audio_1s)))
    spec_min = float(np.min(espectrograma))
    spec_max = float(np.max(espectrograma))
    spec_mean = float(np.mean(espectrograma))
    activos = int(np.sum(espectrograma > umbral))
    print(f"Audio -> Pico: {pico:.4f} | RMS: {rms:.4f}")
    print(f"Spec  -> Min: {spec_min:.3f} | Max: {spec_max:.3f} | Media: {spec_mean:.3f} | Activos: {activos}/6464")


    del audio_1s
    gc.collect()
    t_spec_ms = time.ticks_diff(time.ticks_ms(), t0_spec)

    # 4. Inferencia SNN
    t0_inf = time.ticks_ms()
    idx, conteos = modelo_snn.predecir(espectrograma)
    t_inf_ms = time.ticks_diff(time.ticks_ms(), t0_inf)

    clase = CLASES[idx]
    conteos_lista = [int(conteos[i]) for i in range(len(CLASES))]
    top_spikes = conteos_lista[idx]
    total_spikes = sum(conteos_lista)

    print(f"\nTiempos -> Espectrograma: {t_spec_ms} ms | Inferencia SNN: {t_inf_ms} ms")
    print(f"\nPredicción: {clase} (Spike ganadora: {top_spikes} / Total: {total_spikes})")
    print("Conteos por clase:", conteos_lista)

finally:
    audio_in.deinit()