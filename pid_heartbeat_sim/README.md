# Simulasi PID Detak Jantung 3D

Simulator interaktif sistem kendali PID untuk regulasi detak jantung (BPM) dengan visualisasi anatomi jantung 3D real-time dan sinyal ECG PQRST.

## Menjalankan Aplikasi

```bash
cd pid_heartbeat_sim
python main.py
```

Dependensi (`numpy`, `opencv-python`, `pillow`) dapat dipasang bila belum ada:

```bash
pip install -r requirements.txt
```

## Fitur Utama

1. **Model Pengendali PID Diskrit (`pid.py`)**
   - `u[k] = Kp·e[k] + Ki·∑e·Ts + Kd·(de/dt)`
   - Anti-windup (conditional clamping), filter low-pass orde-1 pada suku D, dan *derivative-on-measurement*.
   - Preset cepat: `Seimbang`, `Hanya P`, `PD Cepat`, `PID Halus`, `Agresif`.

2. **Model Fisiologis Jantung Orde-2 & ECG (`sim.py`)**
   - Dinamika saraf otonom / pacemaker (`τ1`) dan miokardium (`τ2`).
   - Gelombang ECG P-Q-R-S-T real-time dengan frekuensi yang menyesuaikan BPM hasil kendali PID.
   - 5 Skenario: `Istirahat`, `Olahraga` (step 72→135→152→85 BPM), `Aritmia`, `Pemulihan`, dan `Manual`.

3. **Visualisasi Jantung 3D Interaktif (`heart3d.py`)**
   - Ventrikel kiri/kanan dengan sulkus, atrium, arkus aorta + cabang, trunkus pulmonalis, vena kava, arteri koroner, dan jalur konduksi listrik (`SA → AV → Purkinje`).
   - Seret mouse untuk memutar 3D, scroll untuk zoom, serta mode tampilan `Solid 3D`, `X-Ray`, dan `Wireframe`.

4. **Output & Ekspor Data (`plots.py`, `main.py`)**
   - Grafik real-time: Respons BPM vs Target SP, Kontribusi `P / I / D / u`, dan Sinyal ECG PQRST.
   - Metrik: BPM Aktual, Error, Output PID, Overshoot %, RMS Error, Cardiac Output (`L/min`), dan Total Detak.
   - Ekspor data CSV (`C`) dan Screenshot PNG (`S`) ke folder `data/`.
