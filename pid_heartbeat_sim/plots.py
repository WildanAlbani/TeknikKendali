"""Renderer grafik telemetri real-time (BPM, PID P/I/D/u, dan sinyal ECG PQRST)."""
import math
import cv2
import numpy as np

from config import ECG_WINDOW, PLOT_WINDOW


def _nice_step(span: float) -> float:
    raw = max(1e-6, span) / 4.0
    mag = 10.0 ** math.floor(math.log10(raw))
    for m in (1.0, 2.0, 5.0, 10.0):
        if m * mag >= raw:
            return m * mag
    return 10.0 * mag


def _init_panel(w: int, h: int, title: str, legend):
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :] = (34, 26, 21)  # #151A22 dalam BGR
    cv2.rectangle(img, (0, 0), (w - 1, h - 1), (67, 48, 40), 1)
    cv2.putText(img, title, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (240, 233, 229), 1, cv2.LINE_AA)

    lx = w - 8
    for col_bgr, label in reversed(legend):
        (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.34, 1)
        lx -= tw
        cv2.putText(img, label, (lx, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (175, 162, 150), 1, cv2.LINE_AA)
        lx -= 14
        cv2.line(img, (lx, 12), (lx + 10, 12), col_bgr, 2, cv2.LINE_AA)
        lx -= 8
    return img


def draw_timeseries_plot(
    w: int,
    h: int,
    title: str,
    history,
    t_now: float,
    window: float,
    series,
    min_span: float,
    legend,
    fixed_range=None,
    dashed_idx=None,
) -> np.ndarray:
    """Gambar grafik time-series anti-aliased dengan grid dan sumbu otomatis."""
    w = max(180, int(w))
    h = max(110, int(h))
    img = _init_panel(w, h, title, legend)

    ax0, ay0, ax1, ay1 = 46, 28, w - 10, h - 22
    aw, ah = max(20, ax1 - ax0), max(20, ay1 - ay0)
    cv2.rectangle(img, (ax0, ay0), (ax1, ay1), (26, 20, 16), -1)

    t1 = max(window, t_now)
    t0 = t1 - window

    if fixed_range is not None:
        lo, hi = fixed_range
    else:
        vals = [row[idx] for row in history for idx, _, _ in series] if history else [0.0]
        vmin, vmax = min(vals), max(vals)
        pad = max(min_span, (vmax - vmin) * 0.18)
        mid = 0.5 * (vmin + vmax)
        lo = min(vmin - pad * 0.35, mid - min_span * 0.5)
        hi = max(vmax + pad * 0.35, mid + min_span * 0.5)
    span = max(1e-3, hi - lo)

    def x_px(t):
        return int(round(ax0 + (t - t0) / window * aw))

    def y_px(v):
        return int(round(ay0 + (hi - v) / span * ah))

    # Grid horizontal
    st = _nice_step(span)
    v = math.ceil(lo / st) * st
    while v <= hi + 1e-6:
        yy = y_px(v)
        if ay0 <= yy <= ay1:
            gcol = (82, 68, 56) if abs(v) < 1e-6 else (50, 38, 32)
            cv2.line(img, (ax0, yy), (ax1, yy), gcol, 1)
            cv2.putText(img, f"{v:g}", (6, yy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                        (166, 147, 138), 1, cv2.LINE_AA)
        v += st

    # Grid vertikal waktu
    t_step = 5.0 if window >= 15.0 else 1.0
    tv = math.ceil(t0 / t_step) * t_step
    while tv <= t1 + 1e-6:
        xx = x_px(tv)
        if ax0 <= xx <= ax1:
            cv2.line(img, (xx, ay0), (xx, ay1), (50, 38, 32), 1)
            cv2.putText(img, f"{tv:g}s", (xx - 10, h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.34,
                        (166, 147, 138), 1, cv2.LINE_AA)
        tv += t_step

    if len(history) >= 2:
        pts_base = list(history)
        for idx, col_bgr, thick in series:
            pts = []
            for row in pts_base:
                xx = max(ax0, min(ax1, x_px(row[0])))
                yy = max(ay0 + 1, min(ay1 - 1, y_px(row[idx])))
                pts.append((xx, yy))
            if dashed_idx is not None and idx == dashed_idx:
                for i in range(0, len(pts) - 1, 2):
                    cv2.line(img, pts[i], pts[i + 1], col_bgr, thick, cv2.LINE_AA)
            else:
                arr = np.array(pts, dtype=np.int32).reshape(-1, 1, 2)
                cv2.polylines(img, [arr], False, col_bgr, thick, cv2.LINE_AA)

    cv2.rectangle(img, (ax0, ay0), (ax1, ay1), (67, 48, 40), 1)
    return img


def draw_bpm_plot(w: int, h: int, sim) -> np.ndarray:
    # Tuple history: (t, sp, bpm, meas_bpm, u, P, I, D, err)
    return draw_timeseries_plot(
        w, h,
        "Respons BPM",
        sim.history,
        sim.t,
        PLOT_WINDOW,
        series=[
            (1, (71, 181, 255), 2),    # Setpoint (Amber BGR)
            (3, (120, 120, 120), 1),   # Sensor terukur (abu-abu tipis)
            (2, (255, 194, 76), 2),    # BPM Aktual (Cyan BGR)
        ],
        min_span=25.0,
        legend=[
            ((71, 181, 255), "SP"),
            ((255, 194, 76), "BPM"),
        ],
        dashed_idx=1,
    )


def draw_pid_plot(w: int, h: int, sim) -> np.ndarray:
    return draw_timeseries_plot(
        w, h,
        "Keluaran PID (%)",
        sim.history,
        sim.t,
        PLOT_WINDOW,
        series=[
            (5, (250, 165, 96), 1),    # P (Biru)
            (6, (252, 132, 192), 1),   # I (Ungu)
            (7, (153, 211, 52), 1),    # D (Hijau)
            (4, (240, 233, 229), 2),   # Total u (Putih)
        ],
        min_span=30.0,
        legend=[
            ((250, 165, 96), "P"),
            ((252, 132, 192), "I"),
            ((153, 211, 52), "D"),
            ((240, 233, 229), "u"),
        ],
    )


def draw_ecg_plot(w: int, h: int, sim) -> np.ndarray:
    return draw_timeseries_plot(
        w, h,
        f"ECG ({sim.bpm:.0f} BPM)",
        sim.ecg_history,
        sim.t,
        ECG_WINDOW,
        series=[
            (1, (153, 211, 52), 2),    # Gelombang ECG hijau medis
        ],
        min_span=1.6,
        legend=[
            ((153, 211, 52), "mV"),
        ],
        fixed_range=(-0.55, 1.45),
    )
