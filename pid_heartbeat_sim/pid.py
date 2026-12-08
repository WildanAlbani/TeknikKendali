"""Implementasi pengendali PID diskrit untuk regulasi detak jantung.

    u[k] = Kp*e[k] + Ki*Ts*sum(e) + Kd*(de/dt, difilter)

Fitur:
- turunan pada pengukuran (menghindari derivative kick saat setpoint berubah)
- filter low-pass orde-1 pada suku D
- anti-windup dengan integrasi bersyarat (clamping)
"""
import math


class PID:
    def __init__(self, kp: float, ki: float, kd: float, out_min: float, out_max: float):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.out_min = out_min
        self.out_max = out_max
        self.enabled = True
        self.reset()

    def reset(self):
        self.integral = 0.0
        self.d_filt = 0.0
        self.prev_err = 0.0
        self.prev_meas = 0.0
        self.first = True
        self.p = 0.0
        self.d = 0.0
        self.u = 0.0
        self.u_clamped = 0.0

    def update(self, setpoint: float, measurement: float, dt: float, opts) -> float:
        if dt <= 0.0:
            return self.u_clamped

        err = setpoint - measurement

        # --- Proporsional ---
        p = self.kp * err

        # --- Derivatif (dengan filter low-pass orde-1) ---
        if self.first:
            d_raw = 0.0
            self.first = False
        elif opts.d_on_measurement:
            d_raw = -(measurement - self.prev_meas) / dt
        else:
            d_raw = (err - self.prev_err) / dt

        if opts.d_cutoff_hz >= 100.0:
            alpha = 1.0
        else:
            tau_f = 1.0 / (2.0 * math.pi * max(0.1, opts.d_cutoff_hz))
            alpha = dt / (dt + tau_f)
        self.d_filt += alpha * (d_raw - self.d_filt)
        d = self.kd * self.d_filt

        # --- Integral (dengan anti-windup clamping) ---
        i_new = self.integral + self.ki * err * dt
        if opts.anti_windup:
            u_try = p + i_new + d
            if (u_try > self.out_max and err > 0.0) or (u_try < self.out_min and err < 0.0):
                i_new = self.integral
            i_new = max(self.out_min, min(self.out_max, i_new))
        self.integral = i_new

        self.p = p
        self.d = d
        self.u = p + self.integral + d
        self.u_clamped = max(self.out_min, min(self.out_max, self.u))
        self.prev_err = err
        self.prev_meas = measurement
        return self.u_clamped
