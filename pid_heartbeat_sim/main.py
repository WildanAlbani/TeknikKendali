"""Simulasi PID Detak Jantung 3D Interaktif (Python + Tkinter + NumPy + OpenCV).

Jalankan:
    python main.py

Kontrol:
    Seret mouse di area 3D     : Putar jantung 3D (orbit yaw & pitch)
    Scroll mouse di area 3D    : Zoom in / zoom out
    Spasi                      : Jeda / Lanjut simulasi
    R                          : Reset simulasi
    Panah Atas / Bawah         : Target Setpoint BPM +5 / -5
    1 / 2 / 3 / 4              : Kecepatan simulasi 0.5x / 1x / 2x / 4x
    C                          : Simpan histori PID ke CSV (folder data/)
    S                          : Simpan gambar 3D + grafik PNG (folder data/)
"""
import csv
import os
import sys
import time
from datetime import datetime
import tkinter as tk

if sys.platform == "win32":
    try:
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass

import cv2
import numpy as np
from PIL import Image, ImageTk

from config import PALETTE, PRESETS, SCENARIOS, SimOptions
from heart3d import Heart3DRenderer
from plots import draw_bpm_plot, draw_ecg_plot, draw_pid_plot
from sim import HeartSimulation
from widgets import DarkCheck, DarkSlider, PIDBarMeter, PillButton

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")


class HeartPIDApp:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Simulasi PID Detak Jantung 3D")
        self.root.configure(bg=PALETTE["bg"])

        sw = self.root.winfo_screenwidth()
        sh = self.root.winfo_screenheight()
        win_w = min(1440, int(sw * 0.92))
        win_h = min(900, int(sh * 0.88))
        x0 = max(0, (sw - win_w) // 2)
        y0 = max(0, (sh - win_h) // 2)
        self.root.geometry(f"{win_w}x{win_h}+{x0}+{y0}")
        self.root.minsize(1100, 720)

        self.opts = SimOptions()
        self.sim = HeartSimulation(self.opts, "Istirahat")
        self.heart3d = Heart3DRenderer()

        self.speed = 1.0
        self.paused = False
        self.active_tab = "PID"
        self.active_preset = "Seimbang"
        self.drag_pos = None
        self.toast_until = 0.0
        self.toast_msg = ""

        self._photo_3d = None
        self._photo_bpm = None
        self._photo_pid = None
        self._photo_ecg = None
        self._last_frame_3d = None
        self._last_plots = None

        self.sliders = []
        self.checks = []
        self.scenario_btns = {}
        self.speed_btns = {}
        self.preset_btns = {}
        self.mode_btns = {}
        self.tab_btns = {}
        self.tab_frames = {}

        self._build_ui()
        self._bind_keys()
        self._last_tick = time.perf_counter()
        self.root.after(20, self._tick)

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        # ---- Header Bar ----
        hdr = tk.Frame(self.root, bg=PALETTE["bg"], height=52)
        hdr.pack(fill="x", padx=12, pady=(8, 4))
        hdr.pack_propagate(False)

        title_box = tk.Frame(hdr, bg=PALETTE["bg"])
        title_box.pack(side="left", fill="y")
        tk.Label(
            title_box, text="Simulasi PID Detak Jantung 3D",
            bg=PALETTE["bg"], fg=PALETTE["txt"], font=("Segoe UI", 14, "bold"),
        ).pack(anchor="w")
        tk.Label(
            title_box, text="Kendali loop tertutup BPM · Model jantung orde-2 · ECG PQRST real-time",
            bg=PALETTE["bg"], fg=PALETTE["mut"], font=("Segoe UI", 9),
        ).pack(anchor="w")

        # Status badge
        self.status_lbl = tk.Label(
            hdr, text="● Terkunci di Setpoint", bg=PALETTE["panel2"], fg=PALETTE["ok"],
            font=("Segoe UI", 9, "bold"), padx=10, pady=4,
        )
        self.status_lbl.pack(side="right", padx=(8, 0), pady=8)

        # Tombol aksi kanan
        act_box = tk.Frame(hdr, bg=PALETTE["bg"])
        act_box.pack(side="right", pady=8)
        PillButton(act_box, "Screenshot", self.save_screenshot).pack(side="right", padx=3)
        PillButton(act_box, "Simpan CSV", self.save_csv).pack(side="right", padx=3)
        PillButton(act_box, "Reset", self.reset_sim).pack(side="right", padx=3)
        self.pause_btn = PillButton(act_box, "Jeda", self.toggle_pause)
        self.pause_btn.pack(side="right", padx=3)

        # Kecepatan simulasi
        spd_box = tk.Frame(hdr, bg=PALETTE["bg"])
        spd_box.pack(side="right", padx=(0, 10), pady=8)
        for s_val, lab in ((0.5, "0.5×"), (1.0, "1×"), (2.0, "2×"), (4.0, "4×")):
            b = PillButton(spd_box, lab, lambda v=s_val: self.set_speed(v), active=(s_val == self.speed))
            b.pack(side="left", padx=2)
            self.speed_btns[s_val] = b

        # Skenario
        sc_box = tk.Frame(hdr, bg=PALETTE["bg"])
        sc_box.pack(side="right", padx=(0, 12), pady=8)
        for sc in SCENARIOS:
            b = PillButton(sc_box, sc, lambda name=sc: self.set_scenario(name),
                           active=(sc == self.sim.scenario))
            b.pack(side="left", padx=2)
            self.scenario_btns[sc] = b

        tk.Frame(self.root, bg=PALETTE["line"], height=1).pack(fill="x", padx=12)

        # ---- Main Content ----
        main = tk.Frame(self.root, bg=PALETTE["bg"])
        main.pack(fill="both", expand=True, padx=12, pady=8)

        # Kolom kiri (Viewport 3D + Metrik + 3 Grafik)
        left = tk.Frame(main, bg=PALETTE["bg"])
        left.pack(side="left", fill="both", expand=True, padx=(0, 10))

        # Kolom kanan (Panel Kontrol Ber-Tab)
        right = tk.Frame(main, bg=PALETTE["panel"], width=410,
                         highlightthickness=1, highlightbackground=PALETTE["line"])
        right.pack(side="right", fill="y")
        right.pack_propagate(False)

        self._build_left_column(left)
        self._build_right_panel(right)

    def _build_left_column(self, parent):
        # 1. Viewport 3D Jantung
        vp_frame = tk.Frame(parent, bg=PALETTE["panel"],
                            highlightthickness=1, highlightbackground=PALETTE["line"])
        vp_frame.pack(fill="both", expand=True)

        self.canvas_3d = tk.Canvas(vp_frame, bg=PALETTE["bg"], highlightthickness=0, cursor="fleur")
        self.canvas_3d.pack(fill="both", expand=True)
        self.canvas_3d.bind("<Button-1>", self._on_3d_press)
        self.canvas_3d.bind("<B1-Motion>", self._on_3d_drag)
        self.canvas_3d.bind("<ButtonRelease-1>", lambda _e: setattr(self, "drag_pos", None))
        self.canvas_3d.bind("<MouseWheel>", self._on_3d_wheel)

        # Toolbar kecil di bawah viewport 3D
        vp_bar = tk.Frame(vp_frame, bg=PALETTE["panel"], height=36)
        vp_bar.pack(fill="x", padx=8, pady=(0, 6))
        vp_bar.pack_propagate(False)

        tk.Label(vp_bar, text="Kamera 3D:", bg=PALETTE["panel"], fg=PALETTE["mut"],
                 font=("Segoe UI", 8, "bold")).pack(side="left", padx=(2, 6))
        for label, yaw, pitch in (("Depan", -0.35, 0.12), ("Samping", 1.25, 0.08),
                                  ("Atas", -0.25, 1.05), ("Reset 3D", -0.35, 0.12)):
            PillButton(
                vp_bar, label,
                lambda y=yaw, p=pitch, rst=(label == "Reset 3D"): self._cam_preset(y, p, rst),
            ).pack(side="left", padx=2, pady=3)

        tk.Label(vp_bar, text="Mode:", bg=PALETTE["panel"], fg=PALETTE["mut"],
                 font=("Segoe UI", 8, "bold")).pack(side="left", padx=(14, 6))
        for mode in ("Solid 3D", "X-Ray", "Wireframe"):
            b = PillButton(
                vp_bar, mode, lambda m=mode: self.set_render_mode(m),
                active=(self.opts.render_mode == mode),
            )
            b.pack(side="left", padx=2, pady=3)
            self.mode_btns[mode] = b

        self.zoom_lbl = tk.Label(vp_bar, text="Zoom 100%", bg=PALETTE["panel"], fg=PALETTE["mut"],
                                 font=("Consolas", 9))
        self.zoom_lbl.pack(side="right", padx=6)

        # 2. Bar Metrik Ringkas
        met = tk.Frame(parent, bg=PALETTE["panel"], height=58,
                       highlightthickness=1, highlightbackground=PALETTE["line"])
        met.pack(fill="x", pady=(6, 6))
        met.pack_propagate(False)

        self.metric_labels = {}
        metric_defs = (
            ("bpm", "BPM AKTUAL", PALETTE["acc"]),
            ("sp", "TARGET (SP)", PALETTE["sp"]),
            ("err", "ERROR (e)", PALETTE["txt"]),
            ("u", "OUTPUT PID (u)", PALETTE["col_p"]),
            ("os", "OVERSHOOT", PALETTE["warn"]),
            ("rms", "RMS ERROR", PALETTE["mut"]),
            ("co", "CARDIAC OUTPUT", PALETTE["ok"]),
            ("beats", "TOTAL DETAK", PALETTE["txt"]),
        )
        for col_idx, (key, title, col) in enumerate(metric_defs):
            met.columnconfigure(col_idx, weight=1)
            cell = tk.Frame(met, bg=PALETTE["panel"])
            cell.grid(row=0, column=col_idx, sticky="nsew", padx=4, pady=5)
            tk.Label(cell, text=title, bg=PALETTE["panel"], fg=PALETTE["mut"],
                     font=("Segoe UI", 7, "bold")).pack(anchor="w")
            val_lbl = tk.Label(cell, text="—", bg=PALETTE["panel"], fg=col,
                               font=("Consolas", 11, "bold"))
            val_lbl.pack(anchor="w")
            self.metric_labels[key] = val_lbl

        # 3. Tiga Grafik Telemetri Real-Time
        plots_row = tk.Frame(parent, bg=PALETTE["bg"], height=215)
        plots_row.pack(fill="x")
        plots_row.pack_propagate(False)
        for i in range(3):
            plots_row.columnconfigure(i, weight=1, uniform="plot")
        plots_row.rowconfigure(0, weight=1)

        self.plot_canvases = []
        for i in range(3):
            c = tk.Canvas(plots_row, bg=PALETTE["panel"], highlightthickness=0)
            c.grid(row=0, column=i, sticky="nsew", padx=(0 if i == 0 else 6, 0))
            self.plot_canvases.append(c)

    def _build_right_panel(self, parent):
        # Tab Bar
        tab_bar = tk.Frame(parent, bg=PALETTE["panel"], height=42)
        tab_bar.pack(fill="x", padx=8, pady=(8, 4))
        tab_bar.pack_propagate(False)
        for i, name in enumerate(("PID", "Fisiologi", "Gangguan", "Info")):
            tab_bar.columnconfigure(i, weight=1)
            b = PillButton(tab_bar, name, lambda n=name: self.set_tab(n),
                           active=(name == self.active_tab))
            b.grid(row=0, column=i, sticky="ew", padx=2)
            self.tab_btns[name] = b

        tk.Frame(parent, bg=PALETTE["line"], height=1).pack(fill="x")

        body = tk.Frame(parent, bg=PALETTE["panel"])
        body.pack(fill="both", expand=True, padx=12, pady=10)

        for name in ("PID", "Fisiologi", "Gangguan", "Info"):
            f = tk.Frame(body, bg=PALETTE["panel"])
            self.tab_frames[name] = f
        self.tab_frames[self.active_tab].pack(fill="both", expand=True)

        self._build_tab_pid(self.tab_frames["PID"])
        self._build_tab_phys(self.tab_frames["Fisiologi"])
        self._build_tab_dist(self.tab_frames["Gangguan"])
        self._build_tab_info(self.tab_frames["Info"])

    def _add_section(self, parent, title: str):
        tk.Label(parent, text=title, bg=PALETTE["panel"], fg=PALETTE["acc"],
                 font=("Segoe UI", 8, "bold"), anchor="w").pack(fill="x", pady=(8, 4))

    def _add_slider(self, parent, label, get_fn, set_fn, lo, hi, step, fmt):
        s = DarkSlider(parent, label, get_fn, set_fn, lo, hi, step, fmt)
        s.pack(fill="x", pady=2)
        self.sliders.append(s)
        return s

    def _add_check(self, parent, label, get_fn, set_fn):
        c = DarkCheck(parent, label, get_fn, set_fn)
        c.pack(fill="x", pady=3)
        self.checks.append(c)
        return c

    def _build_tab_pid(self, f):
        self._add_section(f, "PRESET PARAMETER PID")
        p_row = tk.Frame(f, bg=PALETTE["panel"])
        p_row.pack(fill="x", pady=(0, 6))
        for i, name in enumerate(PRESETS):
            p_row.columnconfigure(i, weight=1)
            b = PillButton(p_row, name, lambda n=name: self.apply_preset(n),
                           active=(name == self.active_preset))
            b.configure(font=("Segoe UI", 8, "bold" if name == self.active_preset else "normal"), padx=4)
            b.grid(row=0, column=i, sticky="ew", padx=2)
            self.preset_btns[name] = b

        self._add_section(f, "TARGET & PENGUATAN PID")
        o, pid = self.opts, self.sim.pid
        self._add_slider(f, "Target BPM (SP)", lambda: o.setpoint_bpm,
                         lambda v: self._set_manual_sp(v), 40, 180, 1, "{:.0f} BPM")
        self._add_slider(f, "Kp (Proporsional)", lambda: pid.kp,
                         lambda v: setattr(pid, "kp", v), 0.0, 8.0, 0.05, "{:.2f}")
        self._add_slider(f, "Ki (Integral)", lambda: pid.ki,
                         lambda v: setattr(pid, "ki", v), 0.0, 6.0, 0.05, "{:.2f}")
        self._add_slider(f, "Kd (Derivatif)", lambda: pid.kd,
                         lambda v: setattr(pid, "kd", v), 0.0, 2.5, 0.02, "{:.2f}")

        self._add_section(f, "KONTRIBUSI REAL-TIME (P, I, D, u)")
        self.pid_meter = PIDBarMeter(f, [
            ("P", PALETTE["col_p"]),
            ("I", PALETTE["col_i"]),
            ("D", PALETTE["col_d"]),
            ("u", PALETTE["txt"]),
        ])
        self.pid_meter.pack(fill="x", pady=(2, 8))

        self._add_section(f, "OPSI KENDALI DISKRIT")
        self._add_check(f, "Anti-windup (clamping saat saturasi)",
                        lambda: o.anti_windup, lambda v: setattr(o, "anti_windup", v))
        self._add_check(f, "Turunan pada pengukuran (anti derivative-kick)",
                        lambda: o.d_on_measurement, lambda v: setattr(o, "d_on_measurement", v))
        self._add_slider(f, "Frekuensi kendali", lambda: o.control_hz,
                         lambda v: setattr(o, "control_hz", v), 2.0, 60.0, 1.0, "{:.0f} Hz")
        self._add_slider(f, "Filter turunan (LPF)", lambda: o.d_cutoff_hz,
                         lambda v: setattr(o, "d_cutoff_hz", v), 1.0, 100.0, 1.0,
                         lambda v: "tanpa filter" if v >= 100 else f"{v:.0f} Hz")

    def _build_tab_phys(self, f):
        o = self.opts
        self._add_section(f, "PARAMETER MODEL JANTUNG (PLANT ORDE-2)")
        self._add_slider(f, "BPM Basal (Nodus SA)", lambda: o.basal_bpm,
                         lambda v: setattr(o, "basal_bpm", v), 40, 100, 1, "{:.0f} BPM")
        self._add_slider(f, "Waktu saraf otonom τ1", lambda: o.tau_autonomic,
                         lambda v: setattr(o, "tau_autonomic", v), 0.15, 3.0, 0.05, "{:.2f} s")
        self._add_slider(f, "Lag miokardium τ2", lambda: o.tau_cardiac,
                         lambda v: setattr(o, "tau_cardiac", v), 0.20, 3.5, 0.05, "{:.2f} s")
        self._add_slider(f, "Gain aktuator (K)", lambda: o.plant_gain,
                         lambda v: setattr(o, "plant_gain", v), 0.5, 2.5, 0.05, "{:.2f}")
        self._add_slider(f, "Stroke volume dasar", lambda: o.stroke_volume_ml,
                         lambda v: setattr(o, "stroke_volume_ml", v), 45, 100, 1, "{:.0f} mL")

        self._add_section(f, "TAMPILAN JANTUNG 3D")
        self._add_check(f, "Tampilkan jalur konduksi (SA → AV → Purkinje)",
                        lambda: o.show_conduction, lambda v: setattr(o, "show_conduction", v))
        self._add_check(f, "Rotasi 3D otomatis perlahan",
                        lambda: o.auto_rotate_3d, lambda v: setattr(o, "auto_rotate_3d", v))

        note = (
            "Model plant orde-2 memisahkan waktu respons sistem saraf otonom / pacemaker (τ1) "
            "dan respons mekanik otot jantung (τ2). Nilai τ yang besar membuat sistem lebih "
            "lamban dan rentan overshoot bila Kp terlalu tinggi."
        )
        tk.Label(f, text=note, bg=PALETTE["panel"], fg=PALETTE["mut"], font=("Segoe UI", 8),
                 wraplength=375, justify="left").pack(fill="x", pady=(12, 0))

    def _build_tab_dist(self, f):
        o = self.opts
        self._add_section(f, "NOISE & VARIABILITAS FISIOLOGIS")
        self._add_slider(f, "Noise sensor BPM (σ)", lambda: o.sensor_noise,
                         lambda v: setattr(o, "sensor_noise", v), 0.0, 3.0, 0.05, "σ {:.2f}")
        self._add_slider(f, "Sinus aritmia napas", lambda: o.rsa_amp,
                         lambda v: setattr(o, "rsa_amp", v), 0.0, 8.0, 0.25, "±{:.1f} BPM")
        self._add_slider(f, "Beban eksternal tetap", lambda: o.external_load,
                         lambda v: setattr(o, "external_load", v), -35.0, 45.0, 1.0, "{:+.0f} BPM")

        self._add_section(f, "GANGGUAN IMPULS SESAAT")
        btn_row = tk.Frame(f, bg=PALETTE["panel"])
        btn_row.pack(fill="x", pady=4)
        for i, (txt, delta) in enumerate((
            ("Adrenalin +30 BPM", 30.0),
            ("Refleks Vagal -25 BPM", -25.0),
        )):
            btn_row.columnconfigure(i, weight=1)
            PillButton(btn_row, txt, lambda d=delta: self._push_disturbance(d)).grid(
                row=0, column=i, sticky="ew", padx=3
            )
        PillButton(f, "Bersihkan Semua Gangguan", self._clear_disturbance).pack(fill="x", pady=(6, 8))

        hint = (
            "Tips Percobaan:\n"
            "• Aktifkan Beban eksternal +20 BPM lalu pilih preset 'Hanya P' untuk melihat "
            "steady-state error, kemudian ganti ke preset 'Seimbang' (Ki > 0) untuk melihat "
            "integral menghilangkan error tersebut.\n"
            "• Naikkan Noise sensor saat Kd tinggi untuk melihat pentingnya Filter turunan (LPF)."
        )
        tk.Label(f, text=hint, bg=PALETTE["panel"], fg=PALETTE["mut"], font=("Segoe UI", 8),
                 wraplength=375, justify="left").pack(fill="x", pady=(6, 0))

    def _build_tab_info(self, f):
        txt = (
            "PERSAMAAN KENDALI PID DETAK JANTUNG\n"
            "  e(t) = Target_BPM − BPM_terukur\n"
            "  u(t) = Kp·e + Ki·∫e dt + Kd·(de/dt)\n\n"
            "MODEL JANTUNG (ORDE-2)\n"
            "  τ1 · d(drive)/dt = K_plant · u − drive\n"
            "  τ2 · d(BPM)/dt   = (BPM_basal + drive + gangguan) − BPM\n\n"
            "SINKRONISASI 3D & ECG\n"
            "  • Fase jantung φ bertambah sebesar (BPM / 60) · dt.\n"
            "  • Gelombang P memicu kontraksi atrium & nyala Nodus SA.\n"
            "  • Kompleks QRS memicu kontraksi sistol ventrikel 3D + Purkinje.\n"
            "  • Gelombang T menandai relaksasi diastol ventrikel.\n\n"
            "SARAN EKSPERIMEN\n"
            "  1. Pilih skenario 'Olahraga' dan amati lonjakan target 72→135 BPM.\n"
            "  2. Bandingkan preset 'Hanya P', 'PD Cepat', dan 'Seimbang'.\n"
            "  3. Putar jantung 3D dan aktifkan mode 'X-Ray' untuk melihat\n"
            "     jalur konduksi listrik SA → AV → Purkinje di dalam jantung.\n\n"
            "PINTASAN KEYBOARD\n"
            "  Spasi: Jeda · R: Reset · ↑/↓: Target ±5 BPM\n"
            "  1–4: Kecepatan · C: Simpan CSV · S: Screenshot"
        )
        tk.Label(f, text=txt, bg=PALETTE["panel"], fg=PALETTE["txt"],
                 font=("Consolas", 8), justify="left", anchor="nw").pack(fill="both", expand=True)

    # ------------------------------------------------------------------ Aksi
    def _bind_keys(self):
        self.root.bind("<space>", lambda _e: self.toggle_pause())
        self.root.bind("r", lambda _e: self.reset_sim())
        self.root.bind("R", lambda _e: self.reset_sim())
        self.root.bind("c", lambda _e: self.save_csv())
        self.root.bind("C", lambda _e: self.save_csv())
        self.root.bind("s", lambda _e: self.save_screenshot())
        self.root.bind("S", lambda _e: self.save_screenshot())
        self.root.bind("<Up>", lambda _e: self._nudge_sp(5))
        self.root.bind("<Down>", lambda _e: self._nudge_sp(-5))
        for key, spd in (("1", 0.5), ("2", 1.0), ("3", 2.0), ("4", 4.0)):
            self.root.bind(key, lambda _e, v=spd: self.set_speed(v))

    def _toast(self, msg: str):
        self.toast_msg = msg
        self.toast_until = time.perf_counter() + 2.4

    def _set_manual_sp(self, val: float):
        self.opts.setpoint_bpm = val
        if self.sim.scenario in ("Olahraga",):
            self.set_scenario("Manual")

    def _nudge_sp(self, delta: float):
        self.opts.setpoint_bpm = max(40.0, min(180.0, self.opts.setpoint_bpm + delta))
        if self.sim.scenario == "Olahraga":
            self.set_scenario("Manual")
        self._sync_controls()

    def toggle_pause(self):
        self.paused = not self.paused
        self.pause_btn.set_active(self.paused)
        self.pause_btn.configure(text="Lanjut" if self.paused else "Jeda")

    def reset_sim(self):
        self.sim.reset()
        self._toast("Simulasi direset")

    def set_scenario(self, name: str):
        self.sim.set_scenario(name)
        for k, b in self.scenario_btns.items():
            b.set_active(k == name)
        self._sync_controls()
        self._toast(f"Skenario: {name}")

    def set_speed(self, spd: float):
        self.speed = spd
        for k, b in self.speed_btns.items():
            b.set_active(k == spd)

    def set_tab(self, name: str):
        self.tab_frames[self.active_tab].pack_forget()
        self.active_tab = name
        self.tab_frames[name].pack(fill="both", expand=True)
        for k, b in self.tab_btns.items():
            b.set_active(k == name)

    def apply_preset(self, name: str):
        self.sim.apply_preset(name)
        self.active_preset = name
        for k, b in self.preset_btns.items():
            b.set_active(k == name)
        self._sync_controls()
        self._toast(f"Preset PID: {name}")

    def set_render_mode(self, mode: str):
        self.opts.render_mode = mode
        for k, b in self.mode_btns.items():
            b.set_active(k == mode)

    def _cam_preset(self, yaw: float, pitch: float, reset_zoom=False):
        self.heart3d.set_view(yaw, pitch, 1.0 if reset_zoom else None)

    def _push_disturbance(self, delta: float):
        self.sim.trigger_disturbance(delta)
        self._toast(f"Gangguan {delta:+.0f} BPM diberikan")

    def _clear_disturbance(self):
        self.sim.clear_disturbance()
        self._sync_controls()
        self._toast("Semua gangguan dibersihkan")

    def _sync_controls(self):
        for s in self.sliders:
            s.redraw()
        for c in self.checks:
            c.sync()

    # ------------------------------------------------------------------ 3D Mouse
    def _on_3d_press(self, ev):
        self.drag_pos = (ev.x, ev.y)

    def _on_3d_drag(self, ev):
        if self.drag_pos is not None:
            dx = ev.x - self.drag_pos[0]
            dy = ev.y - self.drag_pos[1]
            self.heart3d.orbit(dx, dy)
            self.drag_pos = (ev.x, ev.y)

    def _on_3d_wheel(self, ev):
        factor = 1.12 if ev.delta > 0 else 1.0 / 1.12
        self.heart3d.adjust_zoom(factor)

    # ------------------------------------------------------------------ Ekspor
    def save_csv(self):
        os.makedirs(DATA_DIR, exist_ok=True)
        path = os.path.join(DATA_DIR, datetime.now().strftime("heartbeat_pid_%Y%m%d_%H%M%S.csv"))
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["t_s", "setpoint_bpm", "actual_bpm", "measured_bpm", "u_pct", "P", "I", "D", "error_bpm"])
            for row in self.sim.history:
                w.writerow([f"{v:.4f}" for v in row])
        self._toast(f"CSV disimpan: data/{os.path.basename(path)}")

    def save_screenshot(self):
        if self._last_frame_3d is None or self._last_plots is None:
            return
        os.makedirs(DATA_DIR, exist_ok=True)
        path = os.path.join(DATA_DIR, datetime.now().strftime("heartbeat_3d_%Y%m%d_%H%M%S.png"))
        top = self._last_frame_3d
        p_row = np.hstack(self._last_plots)
        if p_row.shape[1] != top.shape[1]:
            new_h = max(120, int(p_row.shape[0] * top.shape[1] / p_row.shape[1]))
            p_row = cv2.resize(p_row, (top.shape[1], new_h), interpolation=cv2.INTER_AREA)
        comp = np.vstack([top, p_row])
        cv2.imwrite(path, comp)
        self._toast(f"Screenshot disimpan: data/{os.path.basename(path)}")

    # ------------------------------------------------------------------ Loop
    @staticmethod
    def _bgr_to_tk(bgr: np.ndarray) -> ImageTk.PhotoImage:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return ImageTk.PhotoImage(Image.fromarray(rgb))

    def _tick(self):
        now = time.perf_counter()
        real_dt = min(0.05, max(0.001, now - self._last_tick))
        self._last_tick = now

        if not self.paused:
            self.sim.advance(real_dt, self.speed)
            if self.opts.auto_rotate_3d and self.drag_pos is None:
                self.heart3d.orbit(real_dt * 12.0, 0.0)

        self._render_3d()
        self._render_plots()
        self._update_metrics()

        self.root.after(28, self._tick)

    def _render_3d(self):
        c = self.canvas_3d
        w = c.winfo_width()
        h = c.winfo_height()
        if w < 50 or h < 50:
            return

        frame = self.heart3d.render(w, h, self.sim, self.opts)
        self._last_frame_3d = frame
        self._photo_3d = self._bgr_to_tk(frame)

        c.delete("all")
        c.create_image(0, 0, anchor="nw", image=self._photo_3d)

        # HUD Mengambang Kiri Atas (BPM & Target)
        c.create_text(18, 16, anchor="nw", text=f"{self.sim.bpm:5.1f} BPM",
                      fill=PALETTE["acc"], font=("Consolas", 22, "bold"))
        c.create_text(18, 52, anchor="nw",
                      text=f"Target: {self.opts.setpoint_bpm:.0f} BPM   |   Error: {self.sim.err:+.1f} BPM",
                      fill=PALETTE["txt"], font=("Consolas", 10))
        c.create_text(18, 72, anchor="nw",
                      text=f"Fase: {self.sim.cardiac_phase_label()}",
                      fill=PALETTE["sp"], font=("Segoe UI", 9, "bold"))

        # HUD Kanan Atas (Mekanik & Output)
        c.create_text(w - 18, 16, anchor="ne",
                      text=f"Cardiac Output: {self.sim.cardiac_output_lpm():.2f} L/min",
                      fill=PALETTE["ok"], font=("Consolas", 10, "bold"))
        c.create_text(w - 18, 36, anchor="ne",
                      text=f"Kontraksi Ventrikel: {self.sim.vent_sq * 100:4.0f}%",
                      fill=PALETTE["mut"], font=("Consolas", 9))
        c.create_text(w - 18, 54, anchor="ne",
                      text=f"Waktu Simulasi: {self.sim.t:6.1f} s",
                      fill=PALETTE["mut"], font=("Consolas", 9))

        # Petunjuk bawah & Toast
        c.create_text(18, h - 14, anchor="sw",
                      text="Seret: putar 3D  ·  Scroll: zoom  ·  Spasi: jeda  ·  R: reset",
                      fill=PALETTE["mut"], font=("Segoe UI", 8))

        if time.perf_counter() < self.toast_until and self.toast_msg:
            tw = len(self.toast_msg) * 7 + 28
            c.create_rectangle(w // 2 - tw // 2, h - 38, w // 2 + tw // 2, h - 10,
                               fill=PALETTE["panel2"], outline=PALETTE["acc"], width=1)
            c.create_text(w // 2, h - 24, text=self.toast_msg, fill=PALETTE["txt"],
                          font=("Segoe UI", 9, "bold"))

        self.zoom_lbl.configure(text=f"Zoom {self.heart3d.zoom * 100:.0f}%")

    def _render_plots(self):
        drawers = (draw_bpm_plot, draw_pid_plot, draw_ecg_plot)
        photos = []
        frames = []
        for c, fn in zip(self.plot_canvases, drawers):
            w = c.winfo_width()
            h = c.winfo_height()
            if w < 60 or h < 60:
                return
            bgr = fn(w, h, self.sim)
            frames.append(bgr)
            ph = self._bgr_to_tk(bgr)
            photos.append(ph)
            c.delete("all")
            c.create_image(0, 0, anchor="nw", image=ph)
        self._photo_bpm, self._photo_pid, self._photo_ecg = photos
        self._last_plots = frames

    def _update_metrics(self):
        s = self.sim
        self.metric_labels["bpm"].configure(text=f"{s.bpm:5.1f}")
        self.metric_labels["sp"].configure(text=f"{self.opts.setpoint_bpm:5.0f}")
        self.metric_labels["err"].configure(text=f"{s.err:+5.1f}")
        self.metric_labels["u"].configure(text=f"{s.u:+5.1f}%")
        self.metric_labels["os"].configure(text=f"{s.peak_overshoot_pct:4.1f}%")
        self.metric_labels["rms"].configure(text=f"{s.rms_error():4.2f}")
        self.metric_labels["co"].configure(text=f"{s.cardiac_output_lpm():4.2f} L")
        self.metric_labels["beats"].configure(text=f"{s.beats}")

        st_txt, st_kind = s.status()
        self.status_lbl.configure(text=f"● {st_txt}", fg=PALETTE[st_kind])

        if hasattr(self, "pid_meter"):
            pid = s.pid
            self.pid_meter.update_values((pid.p, pid.integral, pid.d, pid.u_clamped), limit=100.0)

        # Sinkronkan slider Target BPM saat skenario Olahraga berjalan
        if self.sim.scenario == "Olahraga" and self.sliders:
            self.sliders[0].redraw()

    def run(self):
        self.root.mainloop()


if __name__ == "__main__":
    HeartPIDApp().run()
