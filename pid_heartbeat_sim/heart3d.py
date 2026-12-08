"""Renderer 3D interaktif jantung anatomis (numpy + OpenCV).

Membangun mesh 3D parametrik untuk:
- Ventrikel kiri & kanan (dengan sulkus interventrikular & apeks miring)
- Atrium kiri & kanan
- Pembuluh besar: Arkus Aorta (+ 3 cabang), Trunkus Pulmonalis, Vena Kava Superior
- Arteri koroner di permukaan ventrikel
- Sistem konduksi listrik: Nodus SA -> Nodus AV -> Berkas His & Purkinje

Mendukung rotasi orbit mouse, zoom, mode Solid 3D / X-Ray / Wireframe,
serta deformasi mekanik sistol-diastol yang sinkron dengan fase ECG & BPM PID.
"""
import math
import cv2
import numpy as np


def _build_tube(centers: np.ndarray, radii: np.ndarray, n_seg: int = 9):
    """Bangun mesh tabung 3D mulus sepanjang kurva pusat."""
    n_pts = len(centers)
    tangents = np.zeros_like(centers)
    tangents[0] = centers[1] - centers[0]
    tangents[-1] = centers[-1] - centers[-2]
    if n_pts > 2:
        tangents[1:-1] = centers[2:] - centers[:-2]
    norms = np.linalg.norm(tangents, axis=1, keepdims=True) + 1e-8
    tangents /= norms

    verts = []
    # Parallel transport frame agar tabung tidak terpilin
    ref = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(tangents[0], ref)) > 0.9:
        ref = np.array([1.0, 0.0, 0.0])
    normal = np.cross(tangents[0], ref)
    normal /= np.linalg.norm(normal) + 1e-8

    angles = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    for i in range(n_pts):
        t = tangents[i]
        normal = normal - np.dot(normal, t) * t
        n_len = np.linalg.norm(normal)
        if n_len < 1e-6:
            alt = np.array([1.0, 0.0, 0.0]) if abs(t[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
            normal = np.cross(t, alt)
            n_len = np.linalg.norm(normal)
        normal /= n_len
        binorm = np.cross(t, normal)
        r = radii[i]
        for a in angles:
            verts.append(centers[i] + r * (math.cos(a) * normal + math.sin(a) * binorm))

    verts = np.array(verts, dtype=np.float32)
    faces = []
    for i in range(n_pts - 1):
        row0 = i * n_seg
        row1 = (i + 1) * n_seg
        for j in range(n_seg):
            jn = (j + 1) % n_seg
            a, b, c, d = row0 + j, row0 + jn, row1 + jn, row1 + j
            faces.append((a, b, c))
            faces.append((a, c, d))
    return verts, np.array(faces, dtype=np.int32)


def _build_ellipsoid(center, radii, nu=12, nv=8):
    """Bangun mesh ellipsoid tertutup."""
    u = np.linspace(0.0, math.pi, nv)
    v = np.linspace(0.0, 2.0 * math.pi, nu, endpoint=False)
    uu, vv = np.meshgrid(u, v, indexing="ij")
    x = radii[0] * np.sin(uu) * np.cos(vv) + center[0]
    y = radii[1] * np.cos(uu) + center[1]
    z = radii[2] * np.sin(uu) * np.sin(vv) + center[2]
    verts = np.stack([x, y, z], axis=-1).reshape(-1, 3).astype(np.float32)

    faces = []
    for i in range(nv - 1):
        for j in range(nu):
            jn = (j + 1) % nu
            a = i * nu + j
            b = i * nu + jn
            c = (i + 1) * nu + jn
            d = (i + 1) * nu + j
            if i > 0:
                faces.append((a, b, c))
            if i < nv - 2:
                faces.append((a, c, d))
    return verts, np.array(faces, dtype=np.int32)


def _build_ventricles(nu=26, nv=17):
    """Bangun mesh miokardium ventrikel anatomis (LV + RV + sulkus + apeks miring)."""
    t_vals = np.linspace(0.00, 0.992, nv)   # atas (bahu basis membulat) -> bawah (apeks)
    theta_vals = np.linspace(0.0, 2.0 * math.pi, nu, endpoint=False)

    verts = []
    for t in t_vals:
        # Profil radial: bahu atas membulat halus, lalu melebar di 1/3 atas & meruncing ke apeks
        if t < 0.14:
            shoulder = 0.58 + 0.42 * math.sin((t / 0.14) * math.pi * 0.5)
        else:
            shoulder = 1.0
        profile = shoulder * (math.sin(math.pi * (0.18 + 0.82 * (1.0 - t)) * 0.62) ** 0.78)
        if t > 0.85:
            profile *= max(0.06, ((1.0 - t) / 0.15) ** 0.55)

        # Kemiringan sumbu jantung menuju apeks kiri-anterior-bawah
        cx = 0.24 * (t ** 1.35)
        cy = 0.26 - 1.42 * t
        cz = 0.12 * math.sin(t * math.pi * 0.7)

        for th in theta_vals:
            # Bentuk asimetris LV (kiri/x+) lebih tebal, RV (kanan/x-) agak memanjang
            rx = 0.66 * profile
            rz = 0.54 * profile
            # Tonjolan RV di sisi kanan-depan
            rv_bulge = 0.14 * profile * math.exp(-((th - 2.35) ** 2) / 0.55)
            # Lekukan sulkus interventrikular anterior & posterior
            sulcus_ant = 0.09 * profile * math.exp(-((th - 1.45) ** 2) / 0.08)
            sulcus_pos = 0.07 * profile * math.exp(-((th - 4.65) ** 2) / 0.09)
            r_mod = 1.0 + rv_bulge - sulcus_ant - sulcus_pos

            x = cx + rx * r_mod * math.cos(th)
            z = cz + rz * r_mod * math.sin(th)
            y = cy
            verts.append((x, y, z))

    # Tambah titik tutup atas & tutup apeks
    top_idx = len(verts)
    verts.append((0.02, 0.28, 0.0))
    apex_idx = len(verts)
    verts.append((0.24, -1.16, 0.08))

    faces = []
    for i in range(nv - 1):
        for j in range(nu):
            jn = (j + 1) % nu
            a = i * nu + j
            b = i * nu + jn
            c = (i + 1) * nu + jn
            d = (i + 1) * nu + j
            faces.append((a, b, c))
            faces.append((a, c, d))

    # Tutup dasar (atas) dan apeks (bawah)
    last_row = (nv - 1) * nu
    for j in range(nu):
        jn = (j + 1) % nu
        faces.append((top_idx, jn, j))
        faces.append((apex_idx, last_row + j, last_row + jn))

    return np.array(verts, dtype=np.float32), np.array(faces, dtype=np.int32)


class Heart3DRenderer:
    def __init__(self):
        self.yaw = -0.35
        self.pitch = 0.12
        self.zoom = 1.0

        self._parts = []
        self._build_anatomy()

    def _add_part(self, name, verts, faces, base_bgr, role):
        self._parts.append({
            "name": name,
            "verts": verts,
            "faces": faces,
            "color": np.array(base_bgr, dtype=np.float32),
            "role": role,
        })

    def _build_anatomy(self):
        # 1. Ventrikel (warna miokardium merah tua-crimson dalam BGR)
        v_verts, v_faces = _build_ventricles()
        self._add_part("ventricles", v_verts, v_faces, (62, 42, 168), "ventricle")

        # 2. Atrium Kanan & Kiri
        ra_v, ra_f = _build_ellipsoid((-0.38, 0.36, -0.02), (0.31, 0.27, 0.28), 12, 8)
        la_v, la_f = _build_ellipsoid((0.28, 0.38, -0.16), (0.29, 0.25, 0.26), 12, 8)
        self._add_part("right_atrium", ra_v, ra_f, (72, 48, 152), "atrium")
        self._add_part("left_atrium", la_v, la_f, (68, 46, 164), "atrium")

        # 3. Arkus Aorta (melengkung ke atas, lalu ke kiri dan posterior)
        s = np.linspace(0.0, 1.0, 14)
        aorta_c = np.column_stack([
            0.05 + 0.14 * np.sin(s * math.pi) + 0.22 * (s ** 1.7),
            0.18 + 0.72 * np.sin(s * math.pi * 0.78),
            0.04 - 0.34 * (s ** 1.4),
        ]).astype(np.float32)
        aorta_r = 0.145 * (1.0 - 0.18 * s)
        ao_v, ao_f = _build_tube(aorta_c, aorta_r, n_seg=9)
        self._add_part("aorta", ao_v, ao_f, (74, 58, 198), "vessel")

        # 3 cabang kecil di puncak arkus aorta
        for bx, bz, lean in ((-0.04, -0.04, -0.08), (0.08, -0.09, 0.02), (0.19, -0.15, 0.10)):
            bc = np.array([
                [bx, 0.78, bz],
                [bx + lean * 0.5, 0.94, bz - 0.02],
                [bx + lean, 1.08, bz - 0.04],
            ], dtype=np.float32)
            bv, bf = _build_tube(bc, np.array([0.048, 0.044, 0.040], dtype=np.float32), n_seg=6)
            self._add_part("aorta_branch", bv, bf, (74, 58, 198), "vessel")

        # 4. Trunkus Pulmonalis (berwarna biru-keunguan terdeoksigenasi)
        sp = np.linspace(0.0, 1.0, 12)
        pulm_c = np.column_stack([
            -0.12 + 0.20 * sp,
            0.22 + 0.46 * np.sin(sp * math.pi * 0.55),
            0.34 - 0.30 * (sp ** 1.1),
        ]).astype(np.float32)
        pulm_r = 0.115 * (1.0 - 0.15 * sp)
        pv, pf = _build_tube(pulm_c, pulm_r, n_seg=10)
        self._add_part("pulmonary", pv, pf, (162, 82, 74), "vessel")

        # Cabang pulmonalis kiri & kanan
        p_left = np.array([[0.06, 0.65, 0.04], [0.34, 0.63, -0.05], [0.56, 0.60, -0.10]], dtype=np.float32)
        plv, plf = _build_tube(p_left, np.array([0.085, 0.075, 0.065], dtype=np.float32), n_seg=7)
        self._add_part("pulm_left", plv, plf, (162, 82, 74), "vessel")

        # 5. Vena Kava Superior
        svc_c = np.array([[-0.38, 0.35, -0.02], [-0.40, 0.68, -0.04], [-0.41, 1.00, -0.05]], dtype=np.float32)
        sv, sf = _build_tube(svc_c, np.array([0.11, 0.105, 0.10], dtype=np.float32), n_seg=8)
        self._add_part("vena_cava", sv, sf, (168, 92, 66), "vessel")

        # 6. Arteri Koroner Permukaan (LAD & RCA)
        lad_t = np.linspace(0.08, 0.86, 12)
        self._coronary_paths = [
            np.column_stack([
                0.04 + 0.18 * (lad_t ** 1.3),
                0.15 - 1.25 * lad_t,
                0.50 * np.sin(math.pi * (0.2 + 0.78 * (1.0 - lad_t))) + 0.04,
            ]).astype(np.float32),
            np.column_stack([
                0.14 + 0.30 * lad_t,
                0.08 - 0.95 * lad_t,
                0.42 * np.sin(math.pi * (0.2 + 0.78 * (1.0 - lad_t))) + 0.03,
            ]).astype(np.float32),
            np.column_stack([
                -0.25 - 0.22 * np.sin(lad_t * 2.2),
                0.14 - 0.85 * lad_t,
                0.44 * np.sin(math.pi * (0.2 + 0.78 * (1.0 - lad_t))) + 0.02,
            ]).astype(np.float32),
        ]

        # 7. Titik & jalur sistem konduksi listrik jantung
        self._sa_node = np.array([-0.44, 0.48, 0.16], dtype=np.float32)
        self._av_node = np.array([-0.08, 0.18, 0.12], dtype=np.float32)
        self._his_path = np.array([
            [-0.44, 0.48, 0.16],
            [-0.25, 0.34, 0.15],
            [-0.08, 0.18, 0.12],
            [0.02, -0.05, 0.10],
            [0.14, -0.52, 0.10],
            [0.21, -0.92, 0.09],
        ], dtype=np.float32)
        self._rb_path = np.array([
            [0.02, -0.05, 0.10],
            [-0.18, -0.48, 0.16],
            [-0.12, -0.82, 0.14],
        ], dtype=np.float32)

    def set_view(self, yaw: float, pitch: float, zoom: float = None):
        self.yaw = yaw
        self.pitch = max(-1.35, min(1.35, pitch))
        if zoom is not None:
            self.zoom = max(0.55, min(2.4, zoom))

    def orbit(self, dx: float, dy: float):
        self.yaw += dx * 0.0085
        self.pitch = max(-1.35, min(1.35, self.pitch + dy * 0.0085))

    def adjust_zoom(self, factor: float):
        self.zoom = max(0.55, min(2.4, self.zoom * factor))

    def _rotation_matrix(self) -> np.ndarray:
        cy, sy = math.cos(self.yaw), math.sin(self.yaw)
        cp, sp = math.cos(self.pitch), math.sin(self.pitch)
        ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float32)
        rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float32)
        return rx @ ry

    def _deform(self, verts: np.ndarray, role: str, atrial_sq: float, vent_sq: float) -> np.ndarray:
        v = verts.copy()
        if role == "ventricle":
            # Sistol ventrikel: kontraksi radial + sedikit torsi (twist) ke atas
            s_xz = 1.0 - 0.135 * vent_sq
            s_y = 1.0 - 0.055 * vent_sq
            v[:, 0] *= s_xz
            v[:, 2] *= s_xz
            v[:, 1] = (v[:, 1] - 0.18) * s_y + 0.18
            twist = 0.09 * vent_sq * np.clip(-v[:, 1], 0.0, 1.2)
            ct = np.cos(twist)
            st = np.sin(twist)
            x_new = v[:, 0] * ct - v[:, 2] * st
            z_new = v[:, 0] * st + v[:, 2] * ct
            v[:, 0], v[:, 2] = x_new, z_new
        elif role == "atrium":
            s_a = 1.0 - 0.115 * atrial_sq
            c = v.mean(axis=0)
            v = c + (v - c) * s_a
        elif role == "vessel":
            # Denyut arteri mengembang saat ejeksi ventrikel
            s_v = 1.0 + 0.075 * vent_sq
            v[:, 0] *= s_v
            v[:, 2] *= s_v
        return v

    def render(self, width: int, height: int, sim, opts) -> np.ndarray:
        """Render jantung 3D ke array BGR uint8 ukuran (height, width, 3)."""
        w = max(120, int(width))
        h = max(120, int(height))

        # Latar belakang gradien gelap + aura denyut jantung
        canvas = np.zeros((h, w, 3), dtype=np.uint8)
        canvas[:, :] = (21, 16, 13)  # #0D1015 dalam BGR

        cx, cy = w // 2, int(h * 0.53)
        pulse = max(sim.vent_sq, sim.atrial_sq * 0.45)
        base_r = min(w, h) * 0.42

        # Aura cahaya halus di belakang jantung (dirender di resolusi 1/4 agar sangat cepat)
        sw_a, sh_a = max(32, w // 4), max(32, h // 4)
        aura_sm = np.zeros((sh_a, sw_a, 3), dtype=np.uint8)
        r_outer = int((base_r * (0.95 + 0.14 * pulse)) / 4.0)
        cv2.circle(aura_sm, (cx // 4, cy // 4), max(4, r_outer), (36, 22, 72), -1)
        cv2.circle(aura_sm, (cx // 4, cy // 4), max(3, int(r_outer * 0.55)), (58, 30, 118), -1)
        aura_sm = cv2.GaussianBlur(aura_sm, (0, 0), sigmaX=max(4, sw_a * 0.06))
        aura = cv2.resize(aura_sm, (w, h), interpolation=cv2.INTER_LINEAR)
        canvas = cv2.add(canvas, aura)

        # Cincin gelombang denyut di lantai/belakang
        ring_r = int(base_r * (0.68 + 0.28 * ((sim.phase - 0.28) % 1.0 if 0.28 <= sim.phase <= 0.75 else 0.0)))
        ring_alpha = max(0.0, 1.0 - abs(sim.phase - 0.42) * 3.2) if 0.26 <= sim.phase <= 0.72 else 0.0
        if ring_alpha > 0.02:
            ring_layer = canvas.copy()
            cv2.ellipse(
                ring_layer,
                (cx, int(h * 0.86)),
                (max(12, ring_r), max(6, int(ring_r * 0.24))),
                0, 0, 360,
                (190, 135, 65),
                1,
                cv2.LINE_AA,
            )
            canvas = cv2.addWeighted(ring_layer, 0.38 * ring_alpha, canvas, 1.0 - 0.38 * ring_alpha, 0)

        rot = self._rotation_matrix()
        cam_dist = 4.6
        fov = min(w, h) * 1.45 * self.zoom

        light_key = np.array([-0.45, 0.62, 0.64], dtype=np.float32)
        light_key /= np.linalg.norm(light_key)
        light_rim = np.array([0.65, -0.25, -0.71], dtype=np.float32)
        light_rim /= np.linalg.norm(light_rim)
        view_dir = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        half_vec = light_key + view_dir
        half_vec /= np.linalg.norm(half_vec)

        tri_pts_all = []
        tri_cols_all = []
        tri_z_all = []

        mode = opts.render_mode
        for part in self._parts:
            v_def = self._deform(part["verts"], part["role"], sim.atrial_sq, sim.vent_sq)
            v_rot = v_def @ rot.T

            # Proyeksi perspektif
            z_cam = cam_dist - v_rot[:, 2]
            inv_z = fov / np.maximum(0.8, z_cam)
            px = cx + v_rot[:, 0] * inv_z
            py = cy - v_rot[:, 1] * inv_z
            pts_2d = np.stack([px, py], axis=-1)

            f = part["faces"]
            p0 = v_rot[f[:, 0]]
            p1 = v_rot[f[:, 1]]
            p2 = v_rot[f[:, 2]]

            normals = np.cross(p1 - p0, p2 - p0)
            n_norm = np.linalg.norm(normals, axis=1, keepdims=True) + 1e-8
            normals /= n_norm

            # Backface culling untuk Solid 3D (X-Ray dan Wireframe menggambar semua sisi)
            if mode == "Solid 3D":
                mask = normals[:, 2] > -0.05
                if not np.any(mask):
                    continue
                f = f[mask]
                normals = normals[mask]
                z_mid = (v_rot[f[:, 0], 2] + v_rot[f[:, 1], 2] + v_rot[f[:, 2], 2]) / 3.0
            else:
                normals = np.where(normals[:, 2:3] < 0, -normals, normals)
                z_mid = (v_rot[f[:, 0], 2] + v_rot[f[:, 1], 2] + v_rot[f[:, 2], 2]) / 3.0

            # Blinn-Phong + Rim lighting
            ndotl = np.clip(normals @ light_key, 0.0, 1.0)
            ndoth = np.clip(normals @ half_vec, 0.0, 1.0)
            spec = (ndoth ** 26) * 0.42
            rim = (1.0 - np.clip(np.abs(normals[:, 2]), 0.0, 1.0)) ** 2.4
            rim_boost = rim * np.clip(normals @ light_rim + 0.5, 0.0, 1.0) * 0.45

            base = part["color"].copy()
            if part["role"] == "ventricle":
                # Sedikit lebih cerah/merah saat sistol terpompa
                base = base * (1.0 + 0.18 * sim.vent_sq)
            elif part["role"] == "atrium":
                base = base * (1.0 + 0.15 * sim.atrial_sq)

            if mode == "X-Ray":
                # Warna holografik biru-cyan medis
                base = np.array([215.0, 150.0, 65.0], dtype=np.float32)
                if part["role"] == "ventricle":
                    base = np.array([225.0, 130.0, 95.0 + 60.0 * sim.vent_sq], dtype=np.float32)

            shade = (0.26 + 0.74 * ndotl)[:, None]
            col = base[None, :] * shade + spec[:, None] * 255.0 + rim_boost[:, None] * np.array([255.0, 194.0, 76.0])
            col = np.clip(col, 0, 255).astype(np.uint8)

            tri_2d = np.round(pts_2d[f]).astype(np.int32)
            tri_pts_all.append(tri_2d)
            tri_cols_all.append(col)
            tri_z_all.append(z_mid)

        if tri_pts_all:
            all_pts = np.concatenate(tri_pts_all, axis=0)
            all_cols = np.concatenate(tri_cols_all, axis=0)
            all_z = np.concatenate(tri_z_all, axis=0)
            order = np.argsort(all_z)  # Painter's algorithm: jauh -> dekat
            cols_list = [tuple(c) for c in all_cols.tolist()]

            if mode == "Solid 3D":
                for idx in order:
                    cv2.fillConvexPoly(canvas, all_pts[idx], cols_list[idx], cv2.LINE_8)
            elif mode == "X-Ray":
                overlay = np.zeros_like(canvas)
                for idx in order[::2]:
                    cv2.fillConvexPoly(overlay, all_pts[idx], cols_list[idx], cv2.LINE_8)
                    cv2.polylines(overlay, [all_pts[idx]], True, (180, 140, 60), 1, cv2.LINE_8)
                canvas = cv2.addWeighted(overlay, 0.34, canvas, 0.92, 0)
            else:  # Wireframe
                for idx in order[::2]:
                    cv2.polylines(canvas, [all_pts[idx]], True, cols_list[idx], 1, cv2.LINE_8)

        # Pembuluh koroner di permukaan anterior
        if mode != "Wireframe":
            for path in self._coronary_paths:
                p_def = self._deform(path, "ventricle", sim.atrial_sq, sim.vent_sq)
                p_rot = p_def @ rot.T
                # Hanya gambar jika menghadap kamera
                if p_rot[:, 2].mean() > -0.15:
                    inv_z = fov / np.maximum(0.8, cam_dist - p_rot[:, 2])
                    pts = np.stack([cx + p_rot[:, 0] * inv_z, cy - p_rot[:, 1] * inv_z], axis=-1)
                    pts_i = np.round(pts).astype(np.int32).reshape(-1, 1, 2)
                    pulse_c = int(160 + 90 * sim.vent_sq)
                    cv2.polylines(canvas, [pts_i], False, (70, 55, min(255, pulse_c)), 2, cv2.LINE_AA)

        # Sistem konduksi listrik SA -> AV -> Purkinje
        if opts.show_conduction:
            self._draw_conduction(canvas, rot, cam_dist, fov, cx, cy, sim)

        return canvas

    def _project_pt(self, pt: np.ndarray, rot: np.ndarray, cam_dist: float, fov: float, cx: int, cy: int):
        pr = pt @ rot.T
        iz = fov / max(0.8, cam_dist - pr[2])
        return int(round(cx + pr[0] * iz)), int(round(cy - pr[1] * iz)), pr[2]

    def _draw_conduction(self, canvas, rot, cam_dist, fov, cx, cy, sim):
        # Jalur konduksi utama + cabang kanan
        for path, glow in ((self._his_path, max(sim.av_glow, sim.purkinje_glow)),
                           (self._rb_path, sim.purkinje_glow)):
            p_def = self._deform(path, "ventricle", sim.atrial_sq, sim.vent_sq)
            p_rot = p_def @ rot.T
            iz = fov / np.maximum(0.8, cam_dist - p_rot[:, 2])
            pts = np.stack([cx + p_rot[:, 0] * iz, cy - p_rot[:, 1] * iz], axis=-1)
            pts_i = np.round(pts).astype(np.int32).reshape(-1, 1, 2)
            col = (
                int(160 + 95 * glow),
                int(180 + 70 * glow),
                int(45 + 190 * glow),
            )
            cv2.polylines(canvas, [pts_i], False, col, 2 if glow > 0.3 else 1, cv2.LINE_AA)

        # Nodus SA, AV, dan titik Purkinje apeks
        nodes = (
            ("SA", self._sa_node, sim.sa_glow, (71, 181, 255)),
            ("AV", self._av_node, sim.av_glow, (255, 194, 76)),
            ("Purkinje", self._his_path[-1], sim.purkinje_glow, (153, 211, 52)),
        )
        for label, pos, glow, col in nodes:
            px, py, _ = self._project_pt(pos, rot, cam_dist, fov, cx, cy)
            r = int(5 + 6 * glow)
            if glow > 0.12:
                halo = canvas.copy()
                cv2.circle(halo, (px, py), r + 8, col, -1, cv2.LINE_AA)
                cv2.addWeighted(halo, 0.35 * glow, canvas, 1.0 - 0.35 * glow, 0, canvas)
            cv2.circle(canvas, (px, py), r, col, -1, cv2.LINE_AA)
            cv2.circle(canvas, (px, py), r + 1, (240, 244, 248), 1, cv2.LINE_AA)
            cv2.putText(canvas, label, (px + r + 5, py + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                        (225, 232, 240), 1, cv2.LINE_AA)
