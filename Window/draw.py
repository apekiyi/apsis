from OpenGL.GL import *
from OpenGL.GL.shaders import compileProgram, compileShader
import numpy as np
import ctypes
from imgui_bundle import imgui


class SeismicDrawer:
    def __init__(self, parent):
        self.p = parent
        self.initialized_primitives = False
        self.flat_program = None
        self.window_vao = None
        self.window_vbo = None

    def _init_primitives(self):
        """Pencereleri ve tx eğrisini çizmek için shader ve VAO/VBO oluşturur."""
        vs_code = """
        #version 330 core
        layout(location = 0) in vec2 aPos;
        uniform mat4 projection;
        void main() {
            gl_Position = projection * vec4(aPos, 0.0, 1.0);
        }
        """
        fs_code = """
        #version 330 core
        uniform vec4 color;
        uniform int isDashed;
        out vec4 FragColor;
        void main() {
            if (isDashed == 1) {
                if (mod(gl_FragCoord.x + gl_FragCoord.y, 20.0) < 10.0) {
                    discard;
                }
            }
            FragColor = color;
        }
        """
        self.flat_program = compileProgram(
            compileShader(vs_code, GL_VERTEX_SHADER),
            compileShader(fs_code, GL_FRAGMENT_SHADER)
        )

        self.window_vao = glGenVertexArrays(1)
        self.window_vbo = glGenBuffers(1)

        glBindVertexArray(self.window_vao)
        glBindBuffer(GL_ARRAY_BUFFER, self.window_vbo)
        glEnableVertexAttribArray(0)
        glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, ctypes.c_void_p(0))

        glBindBuffer(GL_ARRAY_BUFFER, 0)
        glBindVertexArray(0)

        self.initialized_primitives = True

    def ortho(self, l, r, b, t):
        res = np.eye(4, dtype=np.float32)
        res[0, 0] = 2.0 / (r - l)
        res[1, 1] = 2.0 / (t - b)
        res[2, 2] = -1.0
        res[3, 0] = -(r + l) / (r - l)
        res[3, 1] = -(t + b) / (t - b)
        return res

    def handle_inputs(self, w, h):
        if imgui.is_item_hovered():
            mouse_pos = imgui.get_mouse_pos()
            item_pos = imgui.get_item_rect_min()

            rel_x = (mouse_pos.x - item_pos.x) / w
            rel_y = (mouse_pos.y - item_pos.y) / h

            z = self.p.zoom_rect
            real_x = z[0] + (rel_x * (z[2] - z[0]))
            real_y = z[1] + (rel_y * (z[3] - z[1]))

            self.p.mouse_real = (real_x, real_y)

            if imgui.is_mouse_clicked(0):
                self.p.is_selecting = True
                self.p.selection_start_real = (real_x, real_y)
                self.p.selection_start_rel = (rel_x, rel_y)

            if imgui.is_mouse_clicked(1):
                self.p.zoom_rect = [0.0, 0.0, 1.0, 1.0]
                self.p.needs_scroll_sync = True

        if self.p.is_selecting:
            mouse_pos = imgui.get_mouse_pos()
            item_pos = imgui.get_item_rect_min()

            rel_x_curr = max(0.0, min(1.0, (mouse_pos.x - item_pos.x) / w))
            rel_y_curr = max(0.0, min(1.0, (mouse_pos.y - item_pos.y) / h))

            z = self.p.zoom_rect
            real_x_curr = z[0] + (rel_x_curr * (z[2] - z[0]))
            real_y_curr = z[1] + (rel_y_curr * (z[3] - z[1]))

            draw_list = imgui.get_window_draw_list()
            p1 = imgui.ImVec2(item_pos.x + self.p.selection_start_rel[0] * w,
                              item_pos.y + self.p.selection_start_rel[1] * h)
            p2 = imgui.ImVec2(item_pos.x + rel_x_curr * w,
                              item_pos.y + rel_y_curr * h)
            draw_list.add_rect(p1, p2, imgui.get_color_u32((1, 1, 0, 1)), 0, 0, 2.0)

            if imgui.is_mouse_released(0):
                self.p.is_selecting = False
                s_real = self.p.selection_start_real
                self.p.zoom_rect = [
                    min(s_real[0], real_x_curr), min(s_real[1], real_y_curr),
                    max(s_real[0], real_x_curr), max(s_real[1], real_y_curr)
                ]
                self.p.needs_scroll_sync = True

    def draw_density(self, w, h):
        glViewport(0, 0, w, h)
        z = self.p.zoom_rect
        vertices = np.array([
            -1.0, 1.0, z[0], z[1], 1.0, 1.0, z[2], z[1], 1.0, -1.0, z[2], z[3],
            -1.0, 1.0, z[0], z[1], 1.0, -1.0, z[2], z[3], -1.0, -1.0, z[0], z[3]
        ], dtype=np.float32)

        glUseProgram(self.p.density_program)
        glActiveTexture(GL_TEXTURE0)
        glBindTexture(GL_TEXTURE_2D, self.p.seismic_texture)
        glUniform1i(glGetUniformLocation(self.p.density_program, "seismicTex"), 0)
        glUniform1f(glGetUniformLocation(self.p.density_program, "maxAmp"), self.p.current_max_amp)
        glUniform1f(glGetUniformLocation(self.p.density_program, "gain"), self.p.gain)

        glBindVertexArray(self.p.quad_vao)
        glBindBuffer(GL_ARRAY_BUFFER, self.p.quad_vbo)
        glBufferData(GL_ARRAY_BUFFER, vertices.nbytes, vertices, GL_DYNAMIC_DRAW)

        stride = 4 * vertices.itemsize
        glEnableVertexAttribArray(0)
        glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(0))
        glEnableVertexAttribArray(1)
        glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(2 * vertices.itemsize))

        glDrawArrays(GL_TRIANGLES, 0, 6)
        glUseProgram(0)

    def draw_wiggle(self, w, h, projection):
        glViewport(0, 0, w, h)
        glUseProgram(self.p.wiggle_program)
        glActiveTexture(GL_TEXTURE0)
        glBindTexture(GL_TEXTURE_2D, self.p.seismic_texture)
        glUniform1i(glGetUniformLocation(self.p.wiggle_program, "seismicTex"), 0)
        glUniform1i(glGetUniformLocation(self.p.wiggle_program, "numSamples"), self.p.samples_per_trace)
        glUniform1i(glGetUniformLocation(self.p.wiggle_program, "numChannels"), self.p.current_num_channels)
        glUniform1f(glGetUniformLocation(self.p.wiggle_program, "gain"), self.p.gain)
        glUniform1f(glGetUniformLocation(self.p.wiggle_program, "maxValue"), self.p.current_max_amp)
        glUniform4f(glGetUniformLocation(self.p.wiggle_program, "lineColor"), 0.0, 0.0, 0.0, 1.0)
        glUniformMatrix4fv(glGetUniformLocation(self.p.wiggle_program, "projection"), 1, GL_FALSE, projection)

        glLineWidth(1.0)
        glBindVertexArray(self.p.empty_vao)
        trace_loc = glGetUniformLocation(self.p.wiggle_program, "currentTrace")
        for i in range(self.p.current_num_channels):
            glUniform1i(trace_loc, i)
            glDrawArrays(GL_LINE_STRIP, 0, self.p.samples_per_trace)
        glUseProgram(0)

    def draw_variable_area(self, w, h, projection):
        glViewport(0, 0, w, h)
        glUseProgram(self.p.fill_program)
        glActiveTexture(GL_TEXTURE0)
        glBindTexture(GL_TEXTURE_2D, self.p.seismic_texture)
        glUniform1i(glGetUniformLocation(self.p.fill_program, "seismicTex"), 0)
        glUniform1i(glGetUniformLocation(self.p.fill_program, "numSamples"), self.p.samples_per_trace)
        glUniform1i(glGetUniformLocation(self.p.fill_program, "numChannels"), self.p.current_num_channels)
        glUniform1f(glGetUniformLocation(self.p.fill_program, "gain"), self.p.gain)
        glUniform1f(glGetUniformLocation(self.p.fill_program, "maxValue"), self.p.current_max_amp)
        glUniform1i(glGetUniformLocation(self.p.fill_program, "fillMode"), self.p.fill_mode)
        glUniform4f(glGetUniformLocation(self.p.fill_program, "fillColor"), 0.0, 0.0, 0.0, 0.8)
        glUniformMatrix4fv(glGetUniformLocation(self.p.fill_program, "projection"), 1, GL_FALSE, projection)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glBindVertexArray(self.p.empty_vao)
        trace_loc = glGetUniformLocation(self.p.fill_program, "currentTrace")
        for i in range(self.p.current_num_channels):
            glUniform1i(trace_loc, i)
            glDrawArrays(GL_TRIANGLE_STRIP, 0, self.p.samples_per_trace * 2)
        glDisable(GL_BLEND)
        glUseProgram(0)

    def draw_windows_fbo(self, w, h, projection):
        """Sismik veri koordinatlarına sadık kalarak pencereleri ve tx eğrisini OpenGL ile çizer."""
        if not self.initialized_primitives:
            self._init_primitives()

        glUseProgram(self.flat_program)
        glUniformMatrix4fv(glGetUniformLocation(self.flat_program, "projection"), 1, GL_FALSE, projection)
        color_loc = glGetUniformLocation(self.flat_program, "color")
        dashed_loc = glGetUniformLocation(self.flat_program, "isDashed")

        glUniform1i(dashed_loc, 0)

        interval = getattr(self.p, 'sample_interval', 2.0)
        interval_ms = interval / 1000.0 if interval >= 10.0 else (interval * 1000.0 if interval < 1.0 else interval)
        if interval_ms <= 0: interval_ms = 2.0

        nc = getattr(self.p, 'current_num_channels', 0)
        total_time_ms = getattr(self.p, 'samples_per_trace', 0) * interval_ms
        trace_indices = self.p._get_trace_indices_for_current_sp()
        V = max(1.0, getattr(self.p, 'proc_velocity', 1500.0))
        offset_limit = getattr(self.p, 'proc_offset', 0.0)

        # --- YARDIMCI FONKSİYON: SADECE DEEP İÇİN DÜZ PENCERE ---
        def draw_single_window(start_ms, end_ms, rgb_color):
            start_samp = start_ms / interval_ms
            end_samp = end_ms / interval_ms

            vertices = np.array([
                0.0, start_samp, float(nc), start_samp,
                0.0, end_samp, float(nc), end_samp
            ], dtype=np.float32)

            glBindVertexArray(self.window_vao)
            glBindBuffer(GL_ARRAY_BUFFER, self.window_vbo)
            glBufferData(GL_ARRAY_BUFFER, vertices.nbytes, vertices, GL_STREAM_DRAW)

            glEnable(GL_BLEND)
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
            glUniform4f(color_loc, rgb_color[0], rgb_color[1], rgb_color[2], 0.2)
            glDrawArrays(GL_TRIANGLE_STRIP, 0, 4)

            glUniform4f(color_loc, rgb_color[0], rgb_color[1], rgb_color[2], 0.8)
            glLineWidth(1.0)
            glDrawArrays(GL_LINES, 0, 2)
            glDrawArrays(GL_LINES, 2, 2)
            glDisable(GL_BLEND)



        # 1. Above Window (Turuncu - Offset Sınırlı ve TX Hesaplamalı)
        if trace_indices.size > 0 and nc > 0:
            a_start_ms = getattr(self.p, 'proc_above_start', 0.0)
            a_end_ms = getattr(self.p, 'proc_above_end', 400.0)

            strip_vertices, border_top, border_bot = [], [], []

            current_rcvs = self.p.hdr_rcv[trace_indices]
            sorted_order = np.argsort(current_rcvs)
            sorted_indices = trace_indices[sorted_order]

            for i in range(nc):
                g_idx = sorted_indices[i]
                off = self.p.hdr_offset[g_idx] if getattr(self.p, 'hdr_offset', None) is not None else 0.0
                depth = self.p.hdr_rcv_depth[g_idx] if getattr(self.p, 'hdr_rcv_depth', None) is not None else 0.0

                # NMO hiperbolü (tx)
                t0 = (2.0 * depth) / V
                tx_ms = np.sqrt(t0 ** 2 + (off / V) ** 2) * 1000.0

                # Direkt dalga varış zamanı
                t_dir_ms = (abs(off) / V) * 1000.0

                # Alt Sınır: tx eğrisinin 'a_end_ms' kadar üstünden (sığından)
                y_bot_ms = tx_ms - a_end_ms

                # Üst Sınır: Offset limitini geçmediyse direkt dalganın 'a_start_ms' kadar altından (derininden) başlar
          #      if abs(off) > offset_limit:
          #          y_top_ms = a_start_ms
          #      else:
          #          y_top_ms = t_dir_ms + a_start_ms  # DÜZELTME: Direkt dalganın içine girmemesi için a_start_ms eklendi
                y_top_ms=t0*1000-a_start_ms
                # Hata önleyici: Üst sınır alt sınırı geçerse ters dönmesini engelle
                if y_top_ms > y_bot_ms:
                    y_top_ms = y_bot_ms

                y_top = y_top_ms / interval_ms
                y_bot = y_bot_ms / interval_ms
                x = float(i)

                strip_vertices.extend([x, y_top, x, y_bot])
                border_top.extend([x, y_top])
                border_bot.extend([x, y_bot])

            glBindVertexArray(self.window_vao)
            glBindBuffer(GL_ARRAY_BUFFER, self.window_vbo)
            glEnable(GL_BLEND)
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

            v_arr = np.array(strip_vertices, dtype=np.float32)
            glBufferData(GL_ARRAY_BUFFER, v_arr.nbytes, v_arr, GL_STREAM_DRAW)
            glUniform4f(color_loc, 1.0, 0.6, 0.0, 0.2)  # Turuncu Şeffaf Dolgu
            glDrawArrays(GL_TRIANGLE_STRIP, 0, nc * 2)

            glUniform4f(color_loc, 1.0, 0.6, 0.0, 0.8)  # Turuncu Opak Çizgi
            glLineWidth(1.0)

            v_top = np.array(border_top, dtype=np.float32)
            glBufferData(GL_ARRAY_BUFFER, v_top.nbytes, v_top, GL_STREAM_DRAW)
            glDrawArrays(GL_LINE_STRIP, 0, nc)

            v_bot = np.array(border_bot, dtype=np.float32)
            glBufferData(GL_ARRAY_BUFFER, v_bot.nbytes, v_bot, GL_STREAM_DRAW)
            glDrawArrays(GL_LINE_STRIP, 0, nc)

            glDisable(GL_BLEND)

        # 2. Below Window (Yeşil - NMO Hiperbolik TX Hesaplamalı)
        if trace_indices.size > 0 and nc > 0:
            b_start_ms = getattr(self.p, 'proc_below_start', 1100.0)
            b_end_ms = getattr(self.p, 'proc_below_end', 2000.0)

            strip_vertices, border_top, border_bot = [], [], []




            for i in range(nc):
                g_idx = sorted_indices[i]
                off = self.p.hdr_offset[g_idx] if getattr(self.p, 'hdr_offset', None) is not None else 0.0
                depth = self.p.hdr_rcv_depth[g_idx] if getattr(self.p, 'hdr_rcv_depth', None) is not None else 0.0

                t0 = (2.0 * depth) / V
                tx_sec = np.sqrt(t0 ** 2 + (off / V) ** 2)
                tx_ms = tx_sec * 1000.0

                y_top = (b_start_ms + tx_ms) / interval_ms
                y_bot = (b_end_ms + tx_ms) / interval_ms
                x = float(i)

                strip_vertices.extend([x, y_top, x, y_bot])
                border_top.extend([x, y_top])
                border_bot.extend([x, y_bot])

            glBindVertexArray(self.window_vao)
            glBindBuffer(GL_ARRAY_BUFFER, self.window_vbo)
            glEnable(GL_BLEND)
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

            v_arr = np.array(strip_vertices, dtype=np.float32)
            glBufferData(GL_ARRAY_BUFFER, v_arr.nbytes, v_arr, GL_STREAM_DRAW)
            glUniform4f(color_loc, 0.0, 0.8, 0.4, 0.2)
            glDrawArrays(GL_TRIANGLE_STRIP, 0, nc * 2)

            glUniform4f(color_loc, 0.0, 0.8, 0.4, 0.8)
            glLineWidth(1.0)

            v_top = np.array(border_top, dtype=np.float32)
            glBufferData(GL_ARRAY_BUFFER, v_top.nbytes, v_top, GL_STREAM_DRAW)
            glDrawArrays(GL_LINE_STRIP, 0, nc)

            v_bot = np.array(border_bot, dtype=np.float32)
            glBufferData(GL_ARRAY_BUFFER, v_bot.nbytes, v_bot, GL_STREAM_DRAW)
            glDrawArrays(GL_LINE_STRIP, 0, nc)

            glDisable(GL_BLEND)

        # 3. Deep Window (Kırmızı - SONDAN HESAPLANIR)
        deep_in_start = getattr(self.p, 'proc_deep_start', 500.0)
        deep_in_end = getattr(self.p, 'proc_deep_end', 1000.0)
        actual_deep_start = total_time_ms - deep_in_end
        actual_deep_end = total_time_ms - deep_in_start

        draw_single_window(actual_deep_start, actual_deep_end, (1.0, 0.0, 0.0))



        # --- 4. TX EĞRİSİ (Bordo ve Çizikli) ---
        if trace_indices.size > 0 and nc > 0:
            tx_vertices = []
            for i in range(nc):
                g_idx = sorted_indices[i]
                off = self.p.hdr_offset[g_idx] if getattr(self.p, 'hdr_offset', None) is not None else 0.0
                depth = self.p.hdr_rcv_depth[g_idx] if getattr(self.p, 'hdr_rcv_depth', None) is not None else 0.0

                t0 = (2.0 * depth) / V
                tx_sec = np.sqrt(t0 ** 2 + (off / V) ** 2)
                tx_ms = tx_sec * 1000.0

                y_samp = tx_ms / interval_ms
                tx_vertices.extend([float(i), y_samp])

            tx_arr = np.array(tx_vertices, dtype=np.float32)
            glBindVertexArray(self.window_vao)
            glBindBuffer(GL_ARRAY_BUFFER, self.window_vbo)
            glBufferData(GL_ARRAY_BUFFER, tx_arr.nbytes, tx_arr, GL_STREAM_DRAW)

            glUniform1i(dashed_loc, 1)  # Çizikli modu aç
            glUniform4f(color_loc, 0.5, 0.0, 0.13, 1.0)  # Bordo Renk
            glLineWidth(1.0)
            glDrawArrays(GL_LINE_STRIP, 0, nc)
            glUniform1i(dashed_loc, 0)  # Normal duruma geri döndür

        glUseProgram(0)
        glBindVertexArray(0)

    def draw_to_fbo(self, w, h):
        glBindFramebuffer(GL_FRAMEBUFFER, self.p.fbo)
        glViewport(0, 0, w, h)
        glDisable(GL_DEPTH_TEST)
        glClearColor(1.0, 1.0, 1.0, 1.0)
        glClear(GL_COLOR_BUFFER_BIT)

        if not self.p.data_loaded or self.p.current_num_channels == 0:
            glBindFramebuffer(GL_FRAMEBUFFER, 0)
            return

        z = self.p.zoom_rect
        left = z[0] * self.p.current_num_channels
        right = z[2] * self.p.current_num_channels
        top = z[1] * self.p.samples_per_trace
        bottom = z[3] * self.p.samples_per_trace

        projection = self.ortho(left, right, bottom, top)

        if self.p.show_density:
            self.draw_density(w, h)
        if self.p.show_variable:
            self.draw_variable_area(w, h, projection)

        # Wiggle'dan hemen önce pencereleri ve tx eğrisini çiziyoruz
        self.draw_windows_fbo(w, h, projection)

        if self.p.show_wiggle:
            self.draw_wiggle(w, h, projection)

        glBindFramebuffer(GL_FRAMEBUFFER, 0)