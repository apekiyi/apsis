import numpy as np
from pathlib import Path
from imgui_bundle import imgui
from OpenGL.GL import *
import ctypes


class RMSViewer:
    """
    RMS / Kurtosis / Diff harita görüntüleyici.

    Beklenen dosya:
        OUTPUT/rms.dat

    Beklenen kolonlar:
        SP_NO, RCV_NO,
        RMS_ABOVE, RMS_BELOW, RMS_DEEP,
        KURT_ABOVE, KURT_DEEP
    """

    def __init__(self, parent_app):
        self.app = parent_app

        # --- Data ---
        self.data_loaded = False
        self.sp_values = []
        self.rcv_values = []

        self.grid_above = None
        self.grid_below = None
        self.grid_deep = None

        self.grid_kurt_above = None
        self.grid_kurt_deep = None

        # Diff maps
        self.grid_diff_above = None
        self.grid_diff_deep = None

        self.active_grid = None
        self.active_label = "RMS_ABOVE"

        # --- OpenGL ---
        self.initialized = False
        self.program = None
        self.quad_vao = None
        self.quad_vbo = None
        self.fbo = None
        self.fbo_texture = None
        self.fbo_w = 0
        self.fbo_h = 0
        self.data_texture = None

        # --- View ---
        self.gain = 1.0
        self.zoom_rect = [0.0, 0.0, 1.0, 1.0]
        self.needs_scroll_sync = False

        # --- Selection ---
        self.is_selecting = False
        self.sel_start = (0.0, 0.0)
        self.sel_end = (0.0, 0.0)

        # --- Mouse ---
        self.mouse_norm = (0.0, 0.0)
        self.mouse_sp = 0
        self.mouse_rcv = 0
        self.mouse_amp = 0.0

        # --- Color scale ---
        self.vmin = 0.0
        self.vmax = 1.0

    # ──────────────────────────────────────────────
    # Data Loading
    # ──────────────────────────────────────────────

    def _find_rms_file(self):
        try:
            base = Path(__file__).resolve().parent.parent
            p = base / "OUTPUT" / "rms.dat"
            if p.exists():
                return p
        except Exception:
            return None
        return None

    def load_data(self):
        path = self._find_rms_file()
        if path is None:
            raise RuntimeError("rms.dat not found! Expected path: OUTPUT/rms.dat")

        try:
            import pandas as pd
            # DÜZELTME: sep="\t" yerine delim_whitespace=True veya sep=r'\s+' kullanarak
            # boşlukla ayrılmış sütunları hatasız şekilde okuyoruz.
            df = pd.read_csv(path, sep=r'\s+')
        except Exception as e:
            raise RuntimeError(f"rms.dat could not be read: {e}")

        required_cols = [
            "FILE_NO", "RCV_NO",
            "RMS_ABOVE", "RMS_BELOW", "RMS_DEEP",
            "KURT_ABOVE", "KURT_DEEP"
        ]

        missing = [c for c in required_cols if c not in df.columns]
        if missing:
            raise RuntimeError(f"Missing columns in rms.dat: {missing}")

        sp_arr = df["FILE_NO"].values.astype(np.int32)
        rcv_arr = df["RCV_NO"].values.astype(np.int32)

        above = df["RMS_ABOVE"].values.astype(np.float32)
        below = df["RMS_BELOW"].values.astype(np.float32)
        deep = df["RMS_DEEP"].values.astype(np.float32)

        kurt_above = df["KURT_ABOVE"].values.astype(np.float32)
        kurt_deep = df["KURT_DEEP"].values.astype(np.float32)

        # Geri kalan mevcut kodların aynen devam edebilir...

        self.sp_values = sorted(np.unique(sp_arr).tolist())
        self.rcv_values = sorted(np.unique(rcv_arr).tolist())

        n_sp = len(self.sp_values)
        n_rcv = len(self.rcv_values)

        sp_idx = {v: i for i, v in enumerate(self.sp_values)}
        rcv_idx = {v: i for i, v in enumerate(self.rcv_values)}

        self.grid_above = np.zeros((n_sp, n_rcv), dtype=np.float32)
        self.grid_below = np.zeros((n_sp, n_rcv), dtype=np.float32)
        self.grid_deep = np.zeros((n_sp, n_rcv), dtype=np.float32)

        self.grid_kurt_above = np.zeros((n_sp, n_rcv), dtype=np.float32)
        self.grid_kurt_deep = np.zeros((n_sp, n_rcv), dtype=np.float32)

        for i in range(len(sp_arr)):
            si = sp_idx.get(sp_arr[i])
            ri = rcv_idx.get(rcv_arr[i])

            if si is not None and ri is not None:
                self.grid_above[si, ri] = above[i]
                self.grid_below[si, ri] = below[i]
                self.grid_deep[si, ri] = deep[i]

                self.grid_kurt_above[si, ri] = kurt_above[i]
                self.grid_kurt_deep[si, ri] = kurt_deep[i]

        self.grid_diff_above = self._make_diff_grid(
            self.grid_above,
            self.grid_kurt_above
        )

        self.grid_diff_deep = self._make_diff_grid(
            self.grid_deep,
            self.grid_kurt_deep
        )

        self.active_grid = self.grid_above
        self.active_label = "RMS_ABOVE"

        self._update_range()
        self.data_loaded = True

    # ──────────────────────────────────────────────
    # Diff / Normalization
    # ──────────────────────────────────────────────

    def _robust_normalize(self, grid):
        x = np.asarray(grid, dtype=np.float32)
        valid = x[np.isfinite(x) & (x > 0)]

        if len(valid) == 0:
            return np.zeros_like(x, dtype=np.float32)

        p2 = np.percentile(valid, 2.0)
        p98 = np.percentile(valid, 98.0)

        if p98 <= p2:
            return np.zeros_like(x, dtype=np.float32)

        y = (x - p2) / (p98 - p2)
        y = np.clip(y, 0.0, 1.0)

        return y.astype(np.float32)

    def _make_diff_grid(self, rms_grid, kurt_grid):
        rms_log = np.log1p(np.maximum(rms_grid, 0.0))
        kurt_log = np.log1p(np.maximum(kurt_grid, 0.0))

        rms_n = self._robust_normalize(rms_log)
        kurt_n = self._robust_normalize(kurt_log)

        diff = rms_n - kurt_n
        return diff.astype(np.float32)

    def _update_range(self):
        if self.active_grid is None:
            return

        flat = self.active_grid.ravel()
        valid = flat[np.isfinite(flat)]

        if len(valid) == 0:
            self.vmin, self.vmax = 0.0, 1.0
            return

        if self.active_label in ["DIFF_ABOVE", "DIFF_DEEP"]:
            self.vmin, self.vmax = -1.0, 1.0
            return

        nonzero = valid[valid > 0]

        if len(nonzero) == 0:
            self.vmin, self.vmax = 0.0, 1.0
            return

        self.vmin = float(np.percentile(nonzero, 2.0))
        self.vmax = float(np.percentile(nonzero, 98.0))

        if self.vmax <= self.vmin:
            self.vmax = self.vmin + 1.0

    # ──────────────────────────────────────────────
    # OpenGL
    # ──────────────────────────────────────────────

    def _compile_shader(self, src, stype):
        s = glCreateShader(stype)
        glShaderSource(s, src)
        glCompileShader(s)

        if not glGetShaderiv(s, GL_COMPILE_STATUS):
            raise RuntimeError(glGetShaderInfoLog(s).decode())

        return s

    def _create_program(self, vs_src, fs_src):
        vs = self._compile_shader(vs_src, GL_VERTEX_SHADER)
        fs = self._compile_shader(vs_src if False else fs_src, GL_FRAGMENT_SHADER)

        prog = glCreateProgram()
        glAttachShader(prog, vs)
        glAttachShader(prog, fs)
        glLinkProgram(prog)

        if not glGetProgramiv(prog, GL_LINK_STATUS):
            raise RuntimeError(glGetProgramInfoLog(prog).decode())

        glDeleteShader(vs)
        glDeleteShader(fs)

        return prog

    def _init_gl(self):
        vs = """
        #version 330 core
        layout(location=0) in vec2 aPos;
        layout(location=1) in vec2 aUV;
        out vec2 UV;

        void main()
        {
            UV = aUV;
            gl_Position = vec4(aPos, 0.0, 1.0);
        }
        """

        fs = """
        #version 330 core
        in vec2 UV;
        out vec4 FragColor;

        uniform sampler2D dataTex;
        uniform float vmin;
        uniform float vmax;
        uniform float gain;
        uniform vec4 zoom;

        vec3 rainbow(float t)
        {
            t = clamp(t, 0.0, 1.0);

            float r = clamp(1.5 - abs(t * 4.0 - 3.0), 0.0, 1.0);
            float g = clamp(1.5 - abs(t * 4.0 - 2.0), 0.0, 1.0);
            float b = clamp(1.5 - abs(t * 4.0 - 1.0), 0.0, 1.0);

            return vec3(r, g, b);
        }

        void main()
        {
            float sx = zoom.x + UV.x * (zoom.z - zoom.x);
            float sy = zoom.y + (1.0 - UV.y) * (zoom.w - zoom.y);

            float val = texture(dataTex, vec2(sy, sx)).r;

            float t = (val * gain - vmin) / max(0.001, vmax - vmin);

            FragColor = vec4(rainbow(t), 1.0);
        }
        """

        self.program = self._create_program(vs, fs)

        verts = np.array([
            -1, -1, 0, 0,
             1, -1, 1, 0,
             1,  1, 1, 1,
            -1, -1, 0, 0,
             1,  1, 1, 1,
            -1,  1, 0, 1,
        ], dtype=np.float32)

        self.quad_vao = glGenVertexArrays(1)
        self.quad_vbo = glGenBuffers(1)

        glBindVertexArray(self.quad_vao)
        glBindBuffer(GL_ARRAY_BUFFER, self.quad_vbo)
        glBufferData(GL_ARRAY_BUFFER, verts.nbytes, verts, GL_STATIC_DRAW)

        glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 16, ctypes.c_void_p(0))
        glEnableVertexAttribArray(0)

        glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 16, ctypes.c_void_p(8))
        glEnableVertexAttribArray(1)

        glBindVertexArray(0)

        self.fbo = glGenFramebuffers(1)
        self.fbo_texture = glGenTextures(1)
        self.data_texture = glGenTextures(1)

        self.initialized = True

    def _resize_fbo(self, w, h):
        if w == self.fbo_w and h == self.fbo_h:
            return

        self.fbo_w = w
        self.fbo_h = h

        glBindTexture(GL_TEXTURE_2D, self.fbo_texture)
        glTexImage2D(
            GL_TEXTURE_2D,
            0,
            GL_RGBA,
            w,
            h,
            0,
            GL_RGBA,
            GL_UNSIGNED_BYTE,
            None
        )

        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)

        glBindFramebuffer(GL_FRAMEBUFFER, self.fbo)
        glFramebufferTexture2D(
            GL_FRAMEBUFFER,
            GL_COLOR_ATTACHMENT0,
            GL_TEXTURE_2D,
            self.fbo_texture,
            0
        )

        glBindFramebuffer(GL_FRAMEBUFFER, 0)

    def _upload_data_texture(self):
        if self.active_grid is None:
            return

        grid = np.ascontiguousarray(self.active_grid, dtype=np.float32)
        n_sp, n_rcv = grid.shape

        glBindTexture(GL_TEXTURE_2D, self.data_texture)

        glTexImage2D(
            GL_TEXTURE_2D,
            0,
            GL_R32F,
            n_rcv,
            n_sp,
            0,
            GL_RED,
            GL_FLOAT,
            grid
        )

        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)

        glBindTexture(GL_TEXTURE_2D, 0)

    def _draw_to_fbo(self, w, h):
        glBindFramebuffer(GL_FRAMEBUFFER, self.fbo)
        glViewport(0, 0, w, h)

        glClearColor(0.05, 0.05, 0.05, 1.0)
        glClear(GL_COLOR_BUFFER_BIT)

        glUseProgram(self.program)

        glActiveTexture(GL_TEXTURE0)
        glBindTexture(GL_TEXTURE_2D, self.data_texture)

        glUniform1i(glGetUniformLocation(self.program, "dataTex"), 0)
        glUniform1f(glGetUniformLocation(self.program, "vmin"), self.vmin)
        glUniform1f(glGetUniformLocation(self.program, "vmax"), self.vmax)
        glUniform1f(glGetUniformLocation(self.program, "gain"), self.gain)

        z = self.zoom_rect
        glUniform4f(
            glGetUniformLocation(self.program, "zoom"),
            z[0],
            z[1],
            z[2],
            z[3]
        )

        glBindVertexArray(self.quad_vao)
        glDrawArrays(GL_TRIANGLES, 0, 6)

        glBindVertexArray(0)
        glBindFramebuffer(GL_FRAMEBUFFER, 0)

    # ──────────────────────────────────────────────
    # Ticks
    # ──────────────────────────────────────────────

    def _nice_ticks(self, min_v, max_v, max_ticks=10):
        rng = max_v - min_v

        if rng <= 0:
            return 1.0

        raw = rng / max_ticks
        mag = 10 ** int(np.floor(np.log10(raw)))
        n = raw / mag

        if n < 1.5:
            step = 1
        elif n < 3:
            step = 2
        elif n < 7:
            step = 5
        else:
            step = 10

        return max(1.0, step * mag)

    # ──────────────────────────────────────────────
    # Colorbar
    # ──────────────────────────────────────────────

    def _draw_colorbar(self, draw_list, x, y, w, h):
        n_seg = 64
        seg_h = h / n_seg

        for i in range(n_seg):
            t = 1.0 - i / n_seg

            r, g, b = self._rainbow_rgb(t)
            col = imgui.get_color_u32((r, g, b, 1.0))

            draw_list.add_rect_filled(
                imgui.ImVec2(x, y + i * seg_h),
                imgui.ImVec2(x + w, y + (i + 1) * seg_h),
                col
            )

        draw_list.add_rect(
            imgui.ImVec2(x, y),
            imgui.ImVec2(x + w, y + h),
            imgui.get_color_u32((0.8, 0.8, 0.8, 1.0))
        )

        for j in range(6):
            frac = j / 5.0
            val = self.vmin + (1.0 - frac) * (self.vmax - self.vmin)

            if self.active_label in ["DIFF_ABOVE", "DIFF_DEEP"]:
                label = f"{val:.2f}"
            else:
                label = f"{val:.0f}"

            ty = y + frac * h

            draw_list.add_text(
                imgui.ImVec2(x + w + 4, ty - 7),
                imgui.get_color_u32(imgui.Col_.text),
                label
            )

    def _rainbow_rgb(self, t):
        t = max(0.0, min(1.0, t))

        r = max(0.0, min(1.0, 1.5 - abs(t * 4.0 - 3.0)))
        g = max(0.0, min(1.0, 1.5 - abs(t * 4.0 - 2.0)))
        b = max(0.0, min(1.0, 1.5 - abs(t * 4.0 - 1.0)))

        return r, g, b

    # ──────────────────────────────────────────────
    # Main Draw
    # ──────────────────────────────────────────────

    def draw_rms_content(self, panel_w, panel_h):
        if not self.initialized:
            self._init_gl()

        if not self.data_loaded:
            try:
                self.load_data()
                self._upload_data_texture()
            except RuntimeError as e:
                imgui.text_colored((1, 0.3, 0.3, 1), f"Error: {e}")
                return

        self._draw_toolbar()

        left_w = 60.0
        top_h = 28.0
        colorbar_w = 60.0
        status_h = 20.0

        available_w = panel_w - left_w - colorbar_w - 20
        available_h = panel_h - top_h - status_h - 80

        imgui.begin_child("RMS_TL", imgui.ImVec2(left_w, top_h), False)
        imgui.end_child()
        imgui.same_line()

        imgui.begin_child("RMS_TopAxis", imgui.ImVec2(available_w, top_h), False)

        dl_top = imgui.get_window_draw_list()
        p_top = imgui.get_cursor_screen_pos()
        aw = imgui.get_content_region_avail().x

        if self.data_loaded and self.sp_values:
            z = self.zoom_rect
            n_sp = len(self.sp_values)

            sp_min = self.sp_values[
                max(0, min(int(z[0] * n_sp - 0.5), n_sp - 1))
            ]

            sp_max = self.sp_values[
                max(0, min(int(z[2] * n_sp - 0.5), n_sp - 1))
            ]

            step = self._nice_ticks(sp_min, sp_max, max_ticks=10)
            start_sp = int(np.ceil(sp_min / step) * step)
            sp_range = max(0.001, sp_max - sp_min)

            for sp in range(start_sp, int(sp_max) + 1, int(step)):
                xfrac = (sp - sp_min) / sp_range
                xpos = xfrac * aw

                if xpos < 15 or xpos > aw - 15:
                    continue

                label = str(sp)
                ts = imgui.calc_text_size(label)

                dl_top.add_text(
                    imgui.ImVec2(
                        p_top.x + xpos - ts.x / 2,
                        p_top.y + top_h - ts.y - 2
                    ),
                    imgui.get_color_u32(imgui.Col_.text),
                    label
                )

        imgui.end_child()
        imgui.same_line()

        imgui.begin_child("RMS_CBTop", imgui.ImVec2(colorbar_w + 20, top_h), False)
        imgui.end_child()

        imgui.begin_child("RMS_LeftAxis", imgui.ImVec2(left_w, available_h), False)

        dl_left = imgui.get_window_draw_list()
        p_left = imgui.get_cursor_screen_pos()
        ah = imgui.get_content_region_avail().y

        if self.data_loaded and self.rcv_values:
            z = self.zoom_rect
            n_rcv = len(self.rcv_values)

            rcv_min = self.rcv_values[
                max(0, min(int(z[1] * n_rcv - 0.5), n_rcv - 1))
            ]

            rcv_max = self.rcv_values[
                max(0, min(int(z[3] * n_rcv - 0.5), n_rcv - 1))
            ]

            step = self._nice_ticks(rcv_min, rcv_max, max_ticks=10)
            start_rcv = int(np.ceil(rcv_min / step) * step)
            rcv_range = max(0.001, rcv_max - rcv_min)

            for rcv in range(start_rcv, int(rcv_max) + 1, int(step)):
                yfrac = (rcv - rcv_min) / rcv_range
                ypos = yfrac * ah

                if ypos < 10 or ypos > ah - 10:
                    continue

                label = str(rcv)
                ts = imgui.calc_text_size(label)

                dl_left.add_text(
                    imgui.ImVec2(
                        p_left.x + left_w - ts.x - 4,
                        p_left.y + ypos - ts.y / 2
                    ),
                    imgui.get_color_u32(imgui.Col_.text),
                    label
                )

        imgui.end_child()
        imgui.same_line()

        imgui.begin_child(
            "RMS_Viewport",
            imgui.ImVec2(available_w, available_h),
            True,
            imgui.WindowFlags_.horizontal_scrollbar
        )

        vw = imgui.get_content_region_avail().x
        vh = imgui.get_content_region_avail().y

        if vw > 10 and vh > 10:
            z = self.zoom_rect

            w_rect = max(0.001, z[2] - z[0])
            h_rect = max(0.001, z[3] - z[1])

            content_w = vw / w_rect
            content_h = vh / h_rect

            if self.needs_scroll_sync:
                if w_rect < 1.0:
                    imgui.set_scroll_x(
                        (z[0] / (1.0 - w_rect)) * (content_w - vw)
                    )
                else:
                    imgui.set_scroll_x(0)

                if h_rect < 1.0:
                    imgui.set_scroll_y(
                        (z[1] / (1.0 - h_rect)) * (content_h - vh)
                    )
                else:
                    imgui.set_scroll_y(0)

                self.needs_scroll_sync = False

            else:
                if not self.is_selecting:
                    sx = imgui.get_scroll_x()
                    sy = imgui.get_scroll_y()

                    if content_w > vw:
                        z[0] = (sx / (content_w - vw)) * (1.0 - w_rect)
                        z[2] = z[0] + w_rect

                    if content_h > vh:
                        z[1] = (sy / (content_h - vh)) * (1.0 - h_rect)
                        z[3] = z[1] + h_rect

            self._resize_fbo(int(vw), int(vh))
            self._draw_to_fbo(int(vw), int(vh))

            start_cur = imgui.get_cursor_pos()

            imgui.set_cursor_pos(
                imgui.ImVec2(
                    start_cur.x + imgui.get_scroll_x(),
                    start_cur.y + imgui.get_scroll_y()
                )
            )

            imgui.image(
                imgui.ImTextureRef(int(self.fbo_texture)),
                imgui.ImVec2(vw, vh),
                (0, 1),
                (1, 0)
            )

            self._handle_inputs(vw, vh)

            imgui.set_cursor_pos(start_cur)
            imgui.dummy(imgui.ImVec2(content_w, content_h))

        imgui.end_child()
        imgui.same_line()

        imgui.begin_child("RMS_Colorbar", imgui.ImVec2(colorbar_w + 20, available_h), False)

        dl_cb = imgui.get_window_draw_list()
        cb_pos = imgui.get_cursor_screen_pos()

        cb_bar_w = 20
        cb_h = available_h - 10

        self._draw_colorbar(
            dl_cb,
            cb_pos.x + 4,
            cb_pos.y + 5,
            cb_bar_w,
            cb_h
        )

        imgui.end_child()

        imgui.begin_child(
            "RMS_Status",
            imgui.ImVec2(0, status_h),
            False,
            imgui.WindowFlags_.no_scrollbar
        )

        imgui.separator()

        imgui.text(
            f"SP: {self.mouse_sp}  |  "
            f"RCV: {self.mouse_rcv}  |  "
            f"{self.active_label}: {self.mouse_amp:.4f}  |  "
            f"Zoom: [{self.zoom_rect[0]:.2f}-{self.zoom_rect[2]:.2f}, "
            f"{self.zoom_rect[1]:.2f}-{self.zoom_rect[3]:.2f}]"
        )

        imgui.end_child()

    # ──────────────────────────────────────────────
    # Toolbar
    # ──────────────────────────────────────────────

    def _draw_toolbar(self):
        draw_list = imgui.get_window_draw_list()

        imgui.begin_group()

        labels = [
            "RMS_ABOVE",
            "RMS_BELOW",
            "RMS_DEEP",
            "KURT_ABOVE",
            "KURT_DEEP",
            "DIFF_ABOVE",
            "DIFF_DEEP"
        ]

        for label in labels:
            is_active = self.active_label == label

            if is_active:
                imgui.push_style_color(
                    imgui.Col_.button,
                    (0.15, 0.45, 0.15, 1.0)
                )

            if imgui.button(label):
                self.active_label = label

                if label == "RMS_ABOVE":
                    self.active_grid = self.grid_above
                elif label == "RMS_BELOW":
                    self.active_grid = self.grid_below
                elif label == "RMS_DEEP":
                    self.active_grid = self.grid_deep
                elif label == "KURT_ABOVE":
                    self.active_grid = self.grid_kurt_above
                elif label == "KURT_DEEP":
                    self.active_grid = self.grid_kurt_deep
                elif label == "DIFF_ABOVE":
                    self.active_grid = self.grid_diff_above
                elif label == "DIFF_DEEP":
                    self.active_grid = self.grid_diff_deep

                self._update_range()
                self._upload_data_texture()

            if is_active:
                imgui.pop_style_color()

            imgui.same_line()

        imgui.end_group()

        g_min = imgui.get_item_rect_min()
        g_max = imgui.get_item_rect_max()

        g_min.x -= 4
        g_min.y -= 4
        g_max.x += 4
        g_max.y += 4

        draw_list.add_rect(
            g_min,
            g_max,
            imgui.get_color_u32((0.6, 0.6, 0.6, 1.0)),
            4.0
        )

        imgui.same_line(0, 20)

        imgui.set_next_item_width(140)
        _, self.gain = imgui.slider_float(
            "Gain##rms",
            self.gain,
            0.1,
            10.0
        )

        imgui.same_line(0, 20)

        imgui.set_next_item_width(80)

        if self.active_label in ["DIFF_ABOVE", "DIFF_DEEP"]:
            _, self.vmin = imgui.input_float(
                "Min##rms",
                self.vmin,
                step=0,
                step_fast=0,
                format="%.2f"
            )

            imgui.same_line()
            imgui.set_next_item_width(80)

            _, self.vmax = imgui.input_float(
                "Max##rms",
                self.vmax,
                step=0,
                step_fast=0,
                format="%.2f"
            )
        else:
            _, self.vmin = imgui.input_float(
                "Min##rms",
                self.vmin,
                step=0,
                step_fast=0,
                format="%.0f"
            )

            imgui.same_line()
            imgui.set_next_item_width(80)

            _, self.vmax = imgui.input_float(
                "Max##rms",
                self.vmax,
                step=0,
                step_fast=0,
                format="%.0f"
            )

        imgui.spacing()
        imgui.separator()

    # ──────────────────────────────────────────────
    # Inputs
    # ──────────────────────────────────────────────

    def _handle_inputs(self, vw, vh):
        io = imgui.get_io()

        if not imgui.is_window_hovered():
            return

        mouse_pos = io.mouse_pos
        win_pos = imgui.get_window_pos()

        local_x = mouse_pos.x - win_pos.x
        local_y = mouse_pos.y - win_pos.y

        nx = local_x / vw
        ny = local_y / vh

        nx = max(0.0, min(1.0, nx))
        ny = max(0.0, min(1.0, ny))

        z = self.zoom_rect

        data_x = z[0] + nx * (z[2] - z[0])
        data_y = z[1] + ny * (z[3] - z[1])

        self.mouse_norm = (data_x, data_y)

        if self.data_loaded and self.active_grid is not None:
            n_sp = len(self.sp_values)
            n_rcv = len(self.rcv_values)

            sx = z[0] + nx * (z[2] - z[0])
            sy = z[1] + ny * (z[3] - z[1])

            si = int(sx * n_sp - 0.5)
            si = max(0, min(si, n_sp - 1))

            ri = int(sy * n_rcv - 0.5)
            ri = max(0, min(ri, n_rcv - 1))

            self.mouse_sp = self.sp_values[si]
            self.mouse_rcv = self.rcv_values[ri]
            self.mouse_amp = float(self.active_grid[si, ri])

        wheel = io.mouse_wheel

        if wheel != 0.0:
            factor = 0.85 if wheel > 0 else 1.15

            def zoom_axis(lo, hi, frac, fac):
                rng = (hi - lo) * fac
                rng = max(0.01, min(1.0, rng))

                center = lo + frac * (hi - lo)

                new_lo = center - frac * rng
                new_hi = center + (1.0 - frac) * rng

                if new_lo < 0.0:
                    new_lo = 0.0
                    new_hi = rng

                if new_hi > 1.0:
                    new_hi = 1.0
                    new_lo = 1.0 - rng

                return new_lo, new_hi

            if io.key_ctrl:
                z[0], z[2] = zoom_axis(z[0], z[2], nx, factor)
            elif io.key_shift:
                z[1], z[3] = zoom_axis(z[1], z[3], ny, factor)
            else:
                z[0], z[2] = zoom_axis(z[0], z[2], nx, factor)
                z[1], z[3] = zoom_axis(z[1], z[3], ny, factor)

            self.needs_scroll_sync = True

        if imgui.is_mouse_clicked(1) and not self.is_selecting:
            self.zoom_rect = [0.0, 0.0, 1.0, 1.0]
            self.needs_scroll_sync = True

        if imgui.is_mouse_clicked(0):
            self.is_selecting = True

            self.sel_start = (
                z[0] + nx * (z[2] - z[0]),
                z[1] + ny * (z[3] - z[1])
            )

            self.sel_end = self.sel_start

        if self.is_selecting and imgui.is_mouse_down(0):
            self.sel_end = (
                z[0] + nx * (z[2] - z[0]),
                z[1] + ny * (z[3] - z[1])
            )

        if self.is_selecting and imgui.is_mouse_released(0):
            self.is_selecting = False

            dx0, dy0 = self.sel_start
            dx1, dy1 = self.sel_end

            if abs(dx1 - dx0) > 0.005 and abs(dy1 - dy0) > 0.005:
                self.zoom_rect = [
                    min(dx0, dx1),
                    min(dy0, dy1),
                    max(dx0, dx1),
                    max(dy0, dy1)
                ]

                self.needs_scroll_sync = True

        if self.is_selecting:
            dl = imgui.get_window_draw_list()
            wp = imgui.get_window_pos()

            w_rng = max(0.001, z[2] - z[0])
            h_rng = max(0.001, z[3] - z[1])

            rx0 = wp.x + ((self.sel_start[0] - z[0]) / w_rng) * vw
            ry0 = wp.y + ((self.sel_start[1] - z[1]) / h_rng) * vh

            rx1 = wp.x + ((self.sel_end[0] - z[0]) / w_rng) * vw
            ry1 = wp.y + ((self.sel_end[1] - z[1]) / h_rng) * vh

            dl.add_rect_filled(
                imgui.ImVec2(rx0, ry0),
                imgui.ImVec2(rx1, ry1),
                imgui.get_color_u32((1.0, 1.0, 0.0, 0.15))
            )

            dl.add_rect(
                imgui.ImVec2(rx0, ry0),
                imgui.ImVec2(rx1, ry1),
                imgui.get_color_u32((1.0, 1.0, 0.0, 0.9)),
                0.0,
                0,
                1.5
            )