from OpenGL.GL import *
import numpy as np
import ctypes

class SeismicShaderManager:
    def __init__(self, parent):
        self.p = parent # SeismicViewer referansı

    def compile_shader(self, src, shader_type):
        shader = glCreateShader(shader_type)
        glShaderSource(shader, src)
        glCompileShader(shader)
        if not glGetShaderiv(shader, GL_COMPILE_STATUS):
            err = glGetShaderInfoLog(shader).decode()
            raise RuntimeError(f"Shader compile error:\n{err}")
        return shader

    def create_program(self, vs_src, fs_src):
        vs = self.compile_shader(vs_src, GL_VERTEX_SHADER)
        fs = self.compile_shader(fs_src, GL_FRAGMENT_SHADER)
        program = glCreateProgram()
        glAttachShader(program, vs)
        glAttachShader(program, fs)
        glLinkProgram(program)
        if not glGetProgramiv(program, GL_LINK_STATUS):
            err = glGetProgramInfoLog(program).decode()
            raise RuntimeError(f"Shader link error:\n{err}")
        glDeleteShader(vs)
        glDeleteShader(fs)
        return program

    def init_gl(self):
        density_vs = """
        #version 330 core
        layout(location = 0) in vec2 aPos;
        layout(location = 1) in vec2 aUV;
        out vec2 TexCoord;
        void main() {
            TexCoord = aUV;
            gl_Position = vec4(aPos, 0.0, 1.0);
        }
        """
        density_fs = """
        #version 330 core
        in vec2 TexCoord;
        out vec4 FragColor;
        uniform sampler2D seismicTex;
        uniform float maxAmp;
        uniform float gain;
        void main() {
            float amp = texture(seismicTex, vec2(TexCoord.y, TexCoord.x)).r;
            float v = clamp((amp * gain / maxAmp) * 0.5 + 0.5, 0.0, 1.0);
            FragColor = vec4(v, v, v, 1.0);
        }
        """
        wiggle_vs = """
        #version 330 core
        uniform sampler2D seismicTex;
        uniform int numSamples;
        uniform int numChannels;
        uniform int currentTrace;
        uniform float gain;
        uniform float maxValue;
        uniform mat4 projection;
        void main() {
            int sIdx = gl_VertexID;
            float u = float(sIdx) / float(numSamples - 1);
            float v = float(currentTrace) / float(numChannels - 1);
            float amplitude = texture(seismicTex, vec2(u, v)).r;
            float xPos = float(currentTrace) + 0.5 + ((amplitude / maxValue) * gain);
            float yPos = float(sIdx);
            gl_Position = projection * vec4(xPos, yPos, 0.0, 1.0);
        }
        """
        wiggle_fs = """
        #version 330 core
        out vec4 FragColor;
        uniform vec4 lineColor;
        void main() { FragColor = lineColor; }
        """
        fill_vs = """
        #version 330 core
        uniform sampler2D seismicTex;
        uniform int numSamples;
        uniform int numChannels;
        uniform int currentTrace;
        uniform float gain;
        uniform float maxValue;
        uniform int fillMode;
        uniform mat4 projection;
        void main() {
            int sIdx = gl_VertexID / 2;
            int isPeak = gl_VertexID % 2;
            float u = float(sIdx) / float(numSamples - 1);
            float v = float(currentTrace) / float(numChannels - 1);
            float amplitude = texture(seismicTex, vec2(u, v)).r;
            float normalizedAmp = amplitude / maxValue;
            float clippedAmp = 0.0;
            if (fillMode == 1) clippedAmp = max(0.0, normalizedAmp);
            else if (fillMode == -1) clippedAmp = min(0.0, normalizedAmp);
            else clippedAmp = normalizedAmp;
            float xPos = float(currentTrace) + 0.5;
            float yPos = float(sIdx);
            if (isPeak == 1) xPos = float(currentTrace) + 0.5 + clippedAmp * gain;
            gl_Position = projection * vec4(xPos, yPos, 0.0, 1.0);
        }
        """
        fill_fs = """
        #version 330 core
        out vec4 FragColor;
        uniform vec4 fillColor;
        void main() { FragColor = fillColor; }
        """

        self.p.density_program = self.create_program(density_vs, density_fs)
        self.p.wiggle_program = self.create_program(wiggle_vs, wiggle_fs)
        self.p.fill_program = self.create_program(fill_vs, fill_fs)

        self.p.quad_vao = glGenVertexArrays(1)
        self.p.quad_vbo = glGenBuffers(1)
        self.p.empty_vao = glGenVertexArrays(1)
        self.p.fbo = glGenFramebuffers(1)
        self.p.fbo_texture = glGenTextures(1)
        self.p.seismic_texture = glGenTextures(1)
        self.p.initialized = True

    def resize_fbo(self, w, h):
        if w == self.p.fbo_width and h == self.p.fbo_height:
            return
        self.p.fbo_width, self.p.fbo_height = w, h
        glBindTexture(GL_TEXTURE_2D, self.p.fbo_texture)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, None)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        glBindFramebuffer(GL_FRAMEBUFFER, self.p.fbo)
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, self.p.fbo_texture, 0)
        if glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE:
            glBindFramebuffer(GL_FRAMEBUFFER, 0)
            raise RuntimeError("Framebuffer is not complete")
        glBindFramebuffer(GL_FRAMEBUFFER, 0)

    def upload_current_sp_texture(self):
        sp = self.p._get_current_sp()
        if sp is None or self.p.current_texture_sp == sp:
            return
        idx = self.p._get_trace_indices_for_current_sp()
        if idx.size == 0:
            return

        shot_data = np.asarray(self.p.memmap_amp[idx, :], dtype=np.float32)
        self.p.current_num_channels = shot_data.shape[0]
        max_amp = float(np.percentile(np.abs(shot_data), 99.0))
        self.p.current_max_amp = max_amp if max_amp > 1e-12 else 1.0

        shot_data = np.ascontiguousarray(shot_data, dtype=np.float32)
        glBindTexture(GL_TEXTURE_2D, self.p.seismic_texture)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_R32F, self.p.samples_per_trace,
                     self.p.current_num_channels, 0, GL_RED, GL_FLOAT, shot_data)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
        glBindTexture(GL_TEXTURE_2D, 0)
        self.p.current_texture_sp = sp