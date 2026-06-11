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




        if self.p.show_wiggle:
            self.draw_wiggle(w, h, projection)

        glBindFramebuffer(GL_FRAMEBUFFER, 0)