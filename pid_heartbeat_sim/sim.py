"""Simulasi fisiologi detak jantung, sinyal ECG PQRST, dan loop kendali PID."""
import math
import random
from collections import deque

from config import DT_PHYS, ECG_WINDOW, PLOT_WINDOW, PRESETS
from pid import PID


def ecg_pqrst(phase: float) -> float:
    """Bangkitkan tegangan ECG [mV] untuk fase siklus jantung phi in [0, 1)."""
    p = phase % 1.0
    waves = (
        (0.160, 0.16, 0.026),   # Gelombang P (depolarisasi atrium)
        (0.265, -0.14, 0.009),  # Gelombang Q
        (0.295, 1.25, 0.010),   # Puncak R (depolarisasi ventrikel)
        (0.325, -0.32, 0.011),  # Gelombang S
        (0.520, 0.30, 0.044),   # Gelombang T (repolarisasi ventrikel)
    )
    val = 0.0
    for mu, amp, sig in waves:
        d = p - mu
        val += amp * math.exp(-0.5 * (d / sig) ** 2)
    return val


def cardiac_mechanics(phase: float):
    """Hitung kontraksi atrium, kontraksi ventrikel, dan aktivasi konduksi [0..1]."""
    p = phase % 1.0
    # Kontraksi atrium (sesudah gelombang P)
    atrial = math.exp(-0.5 * ((p - 0.21) / 0.045) ** 2)

    # Kontraksi ventrikel (sistol cepat setelah R, relaksasi lebih landai)
    if p < 0.29:
        vent = 0.05 * math.exp(-0.5 * ((p - 0.29) / 0.02) ** 2)
    elif p < 0.38:
        t = (p - 0.29) / 0.09
        vent = math.sin(t * math.pi * 0.5) ** 1.4
    elif p < 0.62:
        t = (p - 0.38) / 0.24
        vent = 0.5 * (1.0 + math.cos(math.pi * t))
    else:
        vent = 0.0

    # Gelombang listrik SA -> AV -> Purkinje
    sa_glow = math.exp(-0.5 * ((p - 0.14) / 0.032) ** 2)
    av_glow = math.exp(-0.5 * ((p - 0.24) / 0.028) ** 2)
    purkinje_glow = math.exp(-0.5 * ((p - 0.31) / 0.032) ** 2)
    return atrial, vent, sa_glow, av_glow, purkinje_glow


class HeartSimulation:
    def __init__(self, opts, scenario: str = "Istirahat"):
        self.opts = opts
        kp, ki, kd = PRESETS["Seimbang"]
        self.pid = PID(kp, ki, kd, -100.0, 100.0)
        self.history = deque()      # (t, sp, bpm, meas_bpm, u, P, I, D, err)
        self.ecg_history = deque()  # (t, mv)
        self.scenario = scenario
        self.set_scenario(scenario)

    def set_scenario(self, name: str):
        self.scenario = name
        self.reset()

    def reset(self):
        o = self.opts
        self.pid.reset()
        self.t = 0.0
        self.ctrl_acc = 1.0
        self.sample_acc = 0.0
        self.ecg_acc = 0.0
        self.time_acc = 0.0

        self.phase = 0.0
        self.beats = 0
        self.disturbance = 0.0
        self._arrhythmia_timer = 0.0

        if self.scenario == "Istirahat":
            o.setpoint_bpm = 72.0
            self.bpm = 58.0
            self.drive_bpm = -4.0
        elif self.scenario == "Olahraga":
            o.setpoint_bpm = 72.0
            self.bpm = 72.0
            self.drive_bpm = (72.0 - o.basal_bpm)
        elif self.scenario == "Aritmia":
            o.setpoint_bpm = 80.0
            self.bpm = 78.0
            self.drive_bpm = (78.0 - o.basal_bpm)
        elif self.scenario == "Pemulihan":
            o.setpoint_bpm = 68.0
            self.bpm = 148.0
            self.drive_bpm = (148.0 - o.basal_bpm)
        else:  # Manual
            self.bpm = o.basal_bpm
            self.drive_bpm = 0.0

        self.meas_bpm = self.bpm
        self.u = 0.0
        self.err = o.setpoint_bpm - self.bpm
        self.ecg_mv = 0.0
        self.atrial_sq = 0.0
        self.vent_sq = 0.0
        self.sa_glow = 0.0
        self.av_glow = 0.0
        self.purkinje_glow = 0.0

        # Metrik respons step
        self.step_ref_start = self.bpm
        self.step_ref_target = o.setpoint_bpm
        self._prev_sp = o.setpoint_bpm
        self.peak_overshoot_pct = 0.0
        self.sum_sq_err = 0.0
        self.n_err = 0

        self.history.clear()
        self.ecg_history.clear()

    def apply_preset(self, name: str):
        kp, ki, kd = PRESETS[name]
        self.pid.kp = kp
        self.pid.ki = ki
        self.pid.kd = kd
        self.pid.integral = 0.0

    def trigger_disturbance(self, delta_bpm: float):
        self.disturbance += delta_bpm

    def clear_disturbance(self):
        self.disturbance = 0.0
        self.opts.external_load = 0.0

    def _update_scenario_profile(self, dt: float):
        o = self.opts
        if self.scenario == "Olahraga":
            if self.t < 2.0:
                o.setpoint_bpm = 72.0
            elif self.t < 12.0:
                o.setpoint_bpm = 135.0
            elif self.t < 22.0:
                o.setpoint_bpm = 152.0
            else:
                o.setpoint_bpm = 85.0
        elif self.scenario == "Aritmia":
            self._arrhythmia_timer += dt
            if self._arrhythmia_timer >= 5.5:
                self._arrhythmia_timer = 0.0
                self.disturbance += random.choice((-24.0, 26.0))

        # Deteksi perubahan setpoint untuk menghitung overshoot
        if abs(o.setpoint_bpm - self._prev_sp) > 1.5:
            self.step_ref_start = self.bpm
            self.step_ref_target = o.setpoint_bpm
            self.peak_overshoot_pct = 0.0
            self.sum_sq_err = 0.0
            self.n_err = 0
            self._prev_sp = o.setpoint_bpm

    def step(self, dt: float):
        o = self.opts
        self.t += dt
        self._update_scenario_profile(dt)

        # Sinus aritmia pernapasan (~0.25 Hz = 15 napas/menit)
        rsa = o.rsa_amp * math.sin(2.0 * math.pi * 0.25 * self.t)

        # Gangguan impuls meluruh perlahan
        self.disturbance *= math.exp(-dt / 3.8)

        # Pengukuran sensor BPM dengan noise
        noise = random.gauss(0.0, o.sensor_noise) if o.sensor_noise > 0.0 else 0.0
        self.meas_bpm = max(30.0, min(220.0, self.bpm + noise))

        # Loop kendali PID pada frekuensi control_hz
        self.ctrl_acc += dt
        ctrl_period = 1.0 / max(1.0, o.control_hz)
        if self.ctrl_acc >= ctrl_period - 1e-9:
            self.u = self.pid.update(o.setpoint_bpm, self.meas_bpm, self.ctrl_acc, o)
            self.ctrl_acc = 0.0

        # Plant fisiologis orde-2: otonom/pacemaker -> miokardium
        tau1 = max(0.05, o.tau_autonomic)
        tau2 = max(0.05, o.tau_cardiac)
        target_drive = o.plant_gain * self.u
        self.drive_bpm += ((target_drive - self.drive_bpm) / tau1) * dt

        target_bpm = o.basal_bpm + self.drive_bpm + rsa + o.external_load + self.disturbance
        self.bpm += ((target_bpm - self.bpm) / tau2) * dt
        self.bpm = max(30.0, min(220.0, self.bpm))

        self.err = o.setpoint_bpm - self.bpm

        # Update fase jantung & ECG
        prev_phase = self.phase
        self.phase = (self.phase + (self.bpm / 60.0) * dt) % 1.0
        if self.phase < prev_phase:
            self.beats += 1

        self.ecg_mv = ecg_pqrst(self.phase) + (noise * 0.015)
        (
            self.atrial_sq,
            self.vent_sq,
            self.sa_glow,
            self.av_glow,
            self.purkinje_glow,
        ) = cardiac_mechanics(self.phase)

        # Hitung overshoot terhadap step terakhir
        span = self.step_ref_target - self.step_ref_start
        if abs(span) > 4.0:
            if span > 0 and self.bpm > self.step_ref_target:
                os_pct = (self.bpm - self.step_ref_target) / span * 100.0
                self.peak_overshoot_pct = max(self.peak_overshoot_pct, os_pct)
            elif span < 0 and self.bpm < self.step_ref_target:
                os_pct = (self.step_ref_target - self.bpm) / abs(span) * 100.0
                self.peak_overshoot_pct = max(self.peak_overshoot_pct, os_pct)

        # Sampling histori ECG (200 Hz)
        self.ecg_acc += dt
        if self.ecg_acc >= 0.005 - 1e-9:
            self.ecg_acc = 0.0
            self.ecg_history.append((self.t, self.ecg_mv))
            while self.ecg_history and self.ecg_history[0][0] < self.t - ECG_WINDOW:
                self.ecg_history.popleft()

        # Sampling histori PID (30 Hz)
        self.sample_acc += dt
        if self.sample_acc >= 1.0 / 30.0 - 1e-9:
            self.sample_acc = 0.0
            self.sum_sq_err += self.err ** 2
            self.n_err += 1
            self.history.append((
                self.t,
                o.setpoint_bpm,
                self.bpm,
                self.meas_bpm,
                self.u,
                self.pid.p,
                self.pid.integral,
                self.pid.d,
                self.err,
            ))
            while self.history and self.history[0][0] < self.t - PLOT_WINDOW:
                self.history.popleft()

    def advance(self, real_dt: float, speed: float):
        self.time_acc += real_dt * speed
        n = 0
        while self.time_acc >= DT_PHYS and n < 250:
            self.step(DT_PHYS)
            self.time_acc -= DT_PHYS
            n += 1
        if n >= 250:
            self.time_acc = 0.0

    def rms_error(self) -> float:
        if self.n_err == 0:
            return 0.0
        return math.sqrt(self.sum_sq_err / self.n_err)

    def cardiac_output_lpm(self) -> float:
        # Efek Frank-Starling ringan saat BPM sangat tinggi
        sv_factor = 1.0 - max(0.0, (self.bpm - 130.0) / 300.0)
        return (self.bpm * self.opts.stroke_volume_ml * sv_factor) / 1000.0

    def cardiac_phase_label(self) -> str:
        if 0.27 <= self.phase <= 0.56:
            return "SISTOL (Kontraksi)"
        if 0.12 <= self.phase < 0.27:
            return "SISTOL ATRIUM"
        return "DIASTOL (Pengisian)"

    def status(self):
        if abs(self.disturbance) > 6.0:
            return "Gangguan Aktif", "bad"
        if abs(self.err) <= 1.8:
            return "Terkunci di Setpoint", "ok"
        if abs(self.err) <= 6.0:
            return "Menstabilkan BPM", "warn"
        return "Menuju Setpoint", "acc"
