"""Konstanta, palet warna, preset PID, dan opsi simulasi detak jantung."""
from dataclasses import dataclass

DT_PHYS = 0.005       # langkah fisika 200 Hz (5 ms)
PLOT_WINDOW = 20.0    # jendela grafik respons PID [detik]
ECG_WINDOW = 6.0      # jendela grafik gelombang ECG [detik]

# Palet warna (konsisten dengan tema gelap teknik kendali / monitor medis)
PALETTE = {
    "bg": "#0D1015",
    "panel": "#151A22",
    "panel2": "#1B2130",
    "line": "#283043",
    "txt": "#E5E9F0",
    "mut": "#8A93A6",
    "acc": "#4CC2FF",
    "sp": "#FFB547",
    "ok": "#4ADE80",
    "warn": "#FACC15",
    "bad": "#F87171",
    "col_p": "#60A5FA",
    "col_i": "#C084FC",
    "col_d": "#34D399",
    "ecg": "#34D399",
    "heart_bright": "#F43F5E",
}

# Preset PID: (Kp, Ki, Kd)
# e = SP - BPM [BPM] -> u = upaya kendali otonom / pacemaker [%], range [-100, +100]
PRESETS = {
    "Seimbang":  (1.80, 1.15, 0.45),
    "Hanya P":   (3.20, 0.00, 0.00),
    "PD Cepat":  (2.80, 0.00, 0.65),
    "PID Halus": (1.25, 0.70, 0.55),
    "Agresif":   (4.50, 3.60, 0.02),
}

SCENARIOS = (
    "Istirahat",
    "Olahraga",
    "Aritmia",
    "Pemulihan",
    "Manual",
)


@dataclass
class SimOptions:
    # --- Target & PID ---
    setpoint_bpm: float = 75.0      # target detak jantung [BPM]
    anti_windup: bool = True        # integrasi bersyarat saat saturasi
    d_on_measurement: bool = True   # hindari derivative kick saat setpoint berubah
    d_cutoff_hz: float = 12.0       # filter low-pass turunan [Hz] (>=100 tanpa filter)
    control_hz: float = 20.0        # frekuensi loop kendali [Hz]

    # --- Fisiologi Jantung (Plant Orde-2) ---
    basal_bpm: float = 62.0         # denyut intrinsik nodus SA tanpa kendali [BPM]
    tau_autonomic: float = 0.85     # konstanta waktu saraf otonom / pacemaker [s]
    tau_cardiac: float = 1.15       # konstanta waktu respons miokardium [s]
    plant_gain: float = 1.25        # penguatan BPM per 1% upaya kendali
    stroke_volume_ml: float = 70.0  # volume sekuncup dasar [mL/detak]

    # --- Gangguan & Variabilitas ---
    sensor_noise: float = 0.35      # noise pembacaan sensor BPM [std BPM]
    rsa_amp: float = 1.5            # sinus aritmia pernapasan [BPM]
    external_load: float = 0.0      # beban aktivitas eksternal [BPM offset]

    # --- Visualisasi 3D ---
    show_conduction: bool = True    # tampilkan sinyal listrik nodus SA/AV & Purkinje
    auto_rotate_3d: bool = True     # rotasi lambat otomatis pada model 3D
    render_mode: str = "Solid 3D"   # "Solid 3D", "X-Ray", "Wireframe"
