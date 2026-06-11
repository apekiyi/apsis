from imgui_bundle import imgui
from OpenGL.GL import *
from pathlib import Path
import ctypes
import numpy as np

# Diğer dosyalardan sınıfları içe aktarıyoruz
from Trace.trace_mgr import SeismicDataManager
from Trace.shader import SeismicShaderManager
from Trace.trace_draw import SeismicDrawer
from Trace.trace_ui import SeismicUI


class TraceViewer:
    def __init__(self):
        # Yöneticileri başlat
        self.data_mgr = SeismicDataManager(self)
        self.shader_mgr = SeismicShaderManager(self)
        self.draw_mgr = SeismicDrawer(self)
        self.ui_mgr = SeismicUI(self)

        # İşlem (Processing) Parametreleri Başlatma
        self.proc_offset = 1000.0
        self.proc_velocity = 1500.0
        self.proc_above_start = 0.0
        self.proc_above_end = 400.0
        self.proc_below_start = 1100.0
        self.proc_below_end = 2000.0
        self.proc_deep_start = 500.0
        self.proc_deep_end = 1000.0

        self.window_line_width = 2.0  # Pencereleri çizen çizgilerin kalınlığı

        # --- YENİ EKLENEN İLERLEME (PROGRESS) DEĞİŞKENLERİ ---
        self.is_calculating_rms = False  # Hesaplama devam ediyor mu?
        self.rms_progress = 0.0  # 0.0 ile 1.0 arası ilerleme yüzdesi
        self.rms_calc_done = False  # İşlem bitti mi?
        self.rms_result_msg = ""  # Bittiğinde gösterilecek mesaj

        # Zoom, Seçim ve Giriş Değişkenleri
        self.zoom_rect = [0.0, 0.0, 1.0, 1.0]
        self.is_selecting = False
        self.selection_start_real = (0.0, 0.0)  # Veri üzerindeki koordinat
        self.selection_start_rel = (0.0, 0.0)  # Ekran (Panel) üzerindeki koordinat
        self.selection_start = (0.0, 0.0)
        self.selection_end = (0.0, 0.0)
        self.needs_scroll_sync = False  # Scrollbar ve Zoom senkronu
        self.sp_input_val = 0  # TextBox için manuel SP girişi
        self.mouse_real = (0.0, 0.0)  # Farenin veri üzerindeki konumu
        self.initialized = False

    # --- Köprü Metodlar ---
    def _get_current_sp(self):
        return self.data_mgr.get_current_sp()

    def _get_trace_indices_for_current_sp(self):
        return self.data_mgr.get_trace_indices_for_current_sp()

    def _init_gl(self):
        self.shader_mgr.init_gl()
        # Not: Pencere (line) shader'ı draw.py içindeki _init_primitives
        # metodu ile ilk ihtiyaç anında otomatik derlenecektir.
        self.initialized = True

    def _load_project_files(self):
        self.data_mgr.load_project_files()

    def _upload_current_sp_texture(self):
        self.shader_mgr.upload_current_sp_texture()

    def _resize_fbo(self, w, h):
        self.shader_mgr.resize_fbo(w, h)

    def _draw_to_fbo(self, w, h):
        self.draw_mgr.draw_to_fbo(w, h)

    def _draw_toolbar(self):
        self.ui_mgr.draw_toolbar()

    def draw_window_content(self, viewport_x, viewport_y, viewport_w, viewport_h):
        if not self.initialized:
            self._init_gl()

        if not hasattr(self, 'data_loaded') or not self.data_loaded:
            try:
                self._load_project_files()
            except RuntimeError as e:
                imgui.text(f"Hata: {e}")
                return

        self._upload_current_sp_texture()
        self.ui_mgr.draw_toolbar()

        # Sol taraf: Sismik Ekran
        imgui.begin_group()
        # Sismik ekranın genişliğini biraz daraltıyoruz (örneğin %75)
        total_w = imgui.get_content_region_avail().x
        self.ui_mgr.draw_seismic_viewport()
        imgui.end_group()

        imgui.same_line()