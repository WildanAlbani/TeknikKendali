"""Widget antarmuka kustom bertema gelap untuk tkinter (tombol, slider, checkbox, meter PID)."""
import tkinter as tk
from config import PALETTE


class PillButton(tk.Button):
    def __init__(self, parent, text, command, width=None, active=False, **kw):
        super().__init__(
            parent,
            text=text,
            command=command,
            relief="flat",
            bd=0,
            cursor="hand2",
            font=("Segoe UI", 9, "bold" if active else "normal"),
            padx=9,
            pady=4,
            highlightthickness=1,
            highlightbackground=PALETTE["line"],
            **kw,
        )
        if width:
            self.configure(width=width)
        self._active = False
        self.set_active(active)

    def set_active(self, active: bool):
        self._active = active
        if active:
            self.configure(
                bg=PALETTE["acc"],
                fg="#00131D",
                activebackground="#6FD0FF",
                activeforeground="#00131D",
                highlightbackground=PALETTE["acc"],
            )
        else:
            self.configure(
                bg=PALETTE["panel2"],
                fg=PALETTE["txt"],
                activebackground="#252E42",
                activeforeground=PALETTE["txt"],
                highlightbackground=PALETTE["line"],
            )


class DarkSlider(tk.Frame):
    """Slider kustom yang sinkron dua arah dengan getter/setter model."""

    def __init__(self, parent, label: str, get_fn, set_fn, vmin: float, vmax: float,
                 step: float, fmt="{:.2f}", label_w=155, val_w=72):
        super().__init__(parent, bg=PALETTE["panel"], height=30)
        self.pack_propagate(False)
        self.get_fn = get_fn
        self.set_fn = set_fn
        self.vmin = vmin
        self.vmax = vmax
        self.step = step
        self.fmt = fmt
        self.dragging = False

        self.lbl = tk.Label(
            self, text=label, bg=PALETTE["panel"], fg=PALETTE["mut"],
            font=("Segoe UI", 9), anchor="w",
        )
        self.lbl.place(x=0, y=5, width=label_w, height=20)

        self.val_lbl = tk.Label(
            self, text="", bg=PALETTE["panel"], fg=PALETTE["txt"],
            font=("Consolas", 9, "bold"), anchor="e",
        )
        self.val_lbl.place(relx=1.0, x=-val_w, y=5, width=val_w, height=20)

        self.canvas = tk.Canvas(
            self, bg=PALETTE["panel"], highlightthickness=0, height=26, cursor="hand2"
        )
        self.canvas.place(x=label_w, y=2, relwidth=1.0, width=-(label_w + val_w + 6), height=26)

        self.canvas.bind("<Button-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)
        self.canvas.bind("<MouseWheel>", self._on_wheel)
        self.canvas.bind("<Configure>", lambda _e: self.redraw())
        self.redraw()

    def _set_from_x(self, px: float):
        w = max(20, self.canvas.winfo_width() - 16)
        r = max(0.0, min(1.0, (px - 8.0) / w))
        v = self.vmin + r * (self.vmax - self.vmin)
        v = round(v / self.step) * self.step
        v = max(self.vmin, min(self.vmax, v))
        self.set_fn(v)
        self.redraw()

    def _on_press(self, ev):
        self.dragging = True
        self._set_from_x(ev.x)

    def _on_drag(self, ev):
        if self.dragging:
            self._set_from_x(ev.x)

    def _on_release(self, _ev):
        self.dragging = False

    def _on_wheel(self, ev):
        delta = 1 if ev.delta > 0 else -1
        v = self.get_fn() + delta * self.step
        v = round(v / self.step) * self.step
        self.set_fn(max(self.vmin, min(self.vmax, v)))
        self.redraw()

    def redraw(self):
        v = self.get_fn()
        txt = self.fmt(v) if callable(self.fmt) else self.fmt.format(v)
        self.val_lbl.configure(text=txt)

        c = self.canvas
        w = c.winfo_width()
        if w <= 10:
            return
        c.delete("all")
        x0, x1 = 8, w - 8
        cy = 13
        c.create_line(x0, cy, x1, cy, fill=PALETTE["bg"], width=6, capstyle=tk.ROUND)
        r = (v - self.vmin) / (self.vmax - self.vmin) if self.vmax > self.vmin else 0.0
        r = max(0.0, min(1.0, r))
        xh = x0 + r * (x1 - x0)
        if xh > x0 + 1:
            c.create_line(x0, cy, xh, cy, fill=PALETTE["acc"], width=6, capstyle=tk.ROUND)
        c.create_oval(xh - 6, cy - 6, xh + 6, cy + 6, fill=PALETTE["txt"], outline=PALETTE["acc"], width=2)


class DarkCheck(tk.Checkbutton):
    def __init__(self, parent, label: str, get_fn, set_fn):
        self.var = tk.BooleanVar(value=bool(get_fn()))
        self.get_fn = get_fn
        self.set_fn = set_fn
        super().__init__(
            parent,
            text=label,
            variable=self.var,
            command=lambda: self.set_fn(bool(self.var.get())),
            bg=PALETTE["panel"],
            fg=PALETTE["txt"],
            activebackground=PALETTE["panel"],
            activeforeground=PALETTE["txt"],
            selectcolor=PALETTE["panel2"],
            font=("Segoe UI", 9),
            anchor="w",
            bd=0,
            highlightthickness=0,
            cursor="hand2",
        )

    def sync(self):
        self.var.set(bool(self.get_fn()))


class PIDBarMeter(tk.Canvas):
    """Bar meter dua-arah untuk menampilkan kontribusi P, I, D, dan u secara langsung."""

    def __init__(self, parent, items):
        super().__init__(parent, bg=PALETTE["panel2"], height=54, highlightthickness=1,
                         highlightbackground=PALETTE["line"])
        self.items = items  # list of (name, color_hex)

    def update_values(self, vals, limit=100.0):
        w = self.winfo_width()
        h = self.winfo_height()
        if w < 40:
            return
        self.delete("all")
        n = len(self.items)
        cw = (w - 16) / n
        for idx, ((name, col), val) in enumerate(zip(self.items, vals)):
            x0 = 8 + idx * cw
            x1 = x0 + cw - 8
            self.create_text(x0, 12, text=f"{name}: {val:+.1f}", anchor="w",
                             fill=PALETTE["mut"], font=("Consolas", 9, "bold"))
            by0, by1 = 28, 36
            self.create_rectangle(x0, by0, x1, by1, fill=PALETTE["bg"], outline="")
            mid = 0.5 * (x0 + x1)
            ratio = max(-1.0, min(1.0, val / limit))
            bw = abs(ratio) * (x1 - x0) * 0.5
            if bw >= 1.0:
                rx0 = mid if ratio >= 0 else mid - bw
                rx1 = mid + bw if ratio >= 0 else mid
                self.create_rectangle(rx0, by0, rx1, by1, fill=col, outline="")
            self.create_line(mid, by0 - 2, mid, by1 + 2, fill=PALETTE["line"], width=1)
