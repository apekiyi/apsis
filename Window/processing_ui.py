import threading
from imgui_bundle import imgui
from pathlib import Path


class SeismicProcessingUI:
    def __init__(self, parent):
        self.p = parent
        # Eğer henüz bir çıktı klasörü tanımlanmadıysa otomatik ata
        if not hasattr(self.p, 'proc_out_folder'):
            # Mevcut dosyanın bir üst klasöründeki OUTPUT klasörünü hedefle
            # Display/processing_ui.py -> .parent (Display) -> .parent (A) -> / "OUTPUT"
            base_path = Path(__file__).resolve().parent.parent / "OUTPUT"

            # Klasör yoksa oluştur (Opsiyonel ama önerilir)
            # base_path.mkdir(parents=True, exist_ok=True)

            self.p.proc_out_folder = str(base_path)

    def draw_processing_controls(self):
        draw_list = imgui.get_window_draw_list()

        # --- GRUP 1: GEOMETRİ ---
        imgui.begin_group()
        group1_x = imgui.get_cursor_pos_x()

        imgui.align_text_to_frame_padding()
        imgui.text("Offset (m):")
        imgui.same_line()
        imgui.set_cursor_pos_x(group1_x + 100)
        imgui.set_next_item_width(70)
        _, self.p.proc_offset = imgui.input_float("##off", getattr(self.p, 'proc_offset', 0.0), step=0, format="%.0f")

        imgui.align_text_to_frame_padding()
        imgui.text("Vel (m/s):")
        imgui.same_line()
        imgui.set_cursor_pos_x(group1_x + 100)
        imgui.set_next_item_width(70)
        _, self.p.proc_velocity = imgui.input_float("##vel", getattr(self.p, 'proc_velocity', 1500.0), step=0,
                                                    format="%.0f")
        imgui.end_group()

        g1_min, g1_max = imgui.get_item_rect_min(), imgui.get_item_rect_max()
        draw_list.add_rect(imgui.ImVec2(g1_min.x - 5, g1_min.y - 5), imgui.ImVec2(g1_max.x + 5, g1_max.y + 5),
                           imgui.get_color_u32((0.6, 0.6, 0.6, 1.0)), 3.0)

        imgui.same_line(0, 20)

        # --- YARDIMCI FONKSİYON: ZAMAN PENCERELERİ ---
        def draw_time_gate(label, start_val, end_val, color):
            imgui.begin_group()
            gate_x = imgui.get_cursor_pos_x()

            imgui.align_text_to_frame_padding()
            imgui.text(label)
            imgui.same_line()
            imgui.set_cursor_pos_x(gate_x + 85)
            imgui.set_next_item_width(60)
            _, start_val = imgui.input_float(f"##{label}_start", start_val, step=0, format="%.0f")
            imgui.same_line()
            imgui.text("-")
            imgui.same_line()
            imgui.set_next_item_width(60)
            _, end_val = imgui.input_float(f"##{label}_end", end_val, step=0, format="%.0f")
            imgui.end_group()

            g_min, g_max = imgui.get_item_rect_min(), imgui.get_item_rect_max()
            draw_list.add_rect(imgui.ImVec2(g_min.x - 3, g_min.y - 3), imgui.ImVec2(g_max.x + 3, g_max.y + 3),
                               imgui.get_color_u32(color), 2.0)
            return start_val, end_val

        # --- GRUP 2: PENCERELER ---
        imgui.begin_group()
        self.p.proc_above_start, self.p.proc_above_end = draw_time_gate(
            "Above:", getattr(self.p, 'proc_above_start', 0.0), getattr(self.p, 'proc_above_end', 400.0),
            (1.0, 0.6, 0.0, 1.0))
        imgui.spacing()

        self.p.proc_below_start, self.p.proc_below_end = draw_time_gate(
            "Below:", getattr(self.p, 'proc_below_start', 1100.0), getattr(self.p, 'proc_below_end', 2000.0),
            (0.0, 0.8, 0.4, 1.0))
        imgui.spacing()

        self.p.proc_deep_start, self.p.proc_deep_end = draw_time_gate(
            "Deep:", getattr(self.p, 'proc_deep_start', 500.0), getattr(self.p, 'proc_deep_end', 1000.0),
            (1.0, 0.0, 0.0, 1.0))
        imgui.end_group()

        imgui.same_line(0, 20)

        # --- GRUP 3: SADECE HESAPLAMA BUTONU ---
        imgui.begin_group()
        imgui.spacing()

        # Klasör giriş kutusunu (input_text) buradan sildik.

        imgui.push_style_color(imgui.Col_.button, (0.2, 0.7, 0.2, 1.0))
        imgui.push_style_color(imgui.Col_.button_hovered, (0.3, 0.8, 0.3, 1.0))
        imgui.push_style_color(imgui.Col_.button_active, (0.1, 0.6, 0.1, 1.0))

        is_calculating = getattr(self.p, 'is_calculating_rms', False)
        if is_calculating:
            imgui.begin_disabled()

        if imgui.button("Compute RMS", imgui.ImVec2(120, 58)):
            if getattr(self.p, 'data_loaded', False):
                # Butona basıldığında klasör yolunu set ediyoruz
                self._set_automatic_output_path()
                self._start_rms_calculation()
            else:
                print("Lütfen önce sismik veri yükleyin.")

        if is_calculating:
            imgui.end_disabled()

        imgui.pop_style_color(3)
        imgui.end_group()

        # Her frame'de popup durumunu kontrol edip çizer
        self._draw_progress_modal()

    def _set_automatic_output_path(self):
        """Çıktı klasörünü bir üst dizindeki OUTPUT olarak ayarlar."""
        # Dosya yapısı: A/Display/processing_ui.py
        # .parent (Display) -> .parent (A) -> / "OUTPUT"
        target_dir = Path(__file__).resolve().parent.parent / "OUTPUT"

        # Klasör yoksa otomatik oluştur
        if not target_dir.exists():
            target_dir.mkdir(parents=True, exist_ok=True)

        # Viewer (parent) üzerindeki değişkeni güncelle
        self.p.proc_out_folder = str(target_dir)

    def _start_rms_calculation(self):
        """Hesaplamayı arkaplan iş parçacığına (Thread) gönderir."""
        self.p.is_calculating_rms = True
        self.p.rms_calc_done = False
        self.p.rms_progress = 0.0
        self.p.rms_result_msg = ""

        from Window.rms_calculator import compute_and_save_rms

        interval = getattr(self.p, 'sample_interval', 2.0)
        interval_ms = interval / 1000.0 if interval >= 10.0 else (interval * 1000.0 if interval < 1.0 else interval)

        # Arka plandan gelen yüzde bilgisini UI değişkenine yazan köprü
        def progress_cb(prog):
            self.p.rms_progress = prog

        # Arka plan işi bitince çalışacak köprü
        def done_cb(success, msg):
            self.p.rms_calc_done = True
            self.p.rms_result_msg = msg
            self.p.is_calculating_rms = False

        # Arka plan görevini (Thread) başlat
        t = threading.Thread(target=compute_and_save_rms, args=(
            self.p.hdr_sp, self.p.hdr_rcv, self.p.hdr_offset, self.p.hdr_rcv_depth, self.p.memmap_amp,
            interval_ms, self.p.samples_per_trace, self.p.proc_offset, self.p.proc_velocity,
            self.p.proc_above_start, self.p.proc_above_end,
            self.p.proc_below_start, self.p.proc_below_end,
            self.p.proc_deep_start, self.p.proc_deep_end,
            self.p.proc_out_folder, progress_cb, done_cb
        ))
        t.daemon = True  # Program kapanırsa thread de ölsün
        t.start()

    def _draw_progress_modal(self):
        """Ekrana bir uyarı/ilerleme kutusu çıkartır."""
        # Popup'ı tetikle
        if getattr(self.p, 'is_calculating_rms', False) or getattr(self.p, 'rms_calc_done', False):
            imgui.open_popup("RMS Processing")

        # Popup özellikleri (Arkaplanı tıklanamaz yapar)
        flags = imgui.WindowFlags_.always_auto_resize | imgui.WindowFlags_.no_saved_settings

        if imgui.begin_popup_modal("RMS Processing", None, flags)[0]:
            if getattr(self.p, 'is_calculating_rms', False):
                imgui.text("Calculating RMS values, please wait...")
                imgui.spacing()
                # Yüzdelik İlerleme Çubuğu
                imgui.progress_bar(getattr(self.p, 'rms_progress', 0.0), imgui.ImVec2(300, 20))

            elif getattr(self.p, 'rms_calc_done', False):
                imgui.text(getattr(self.p, 'rms_result_msg', "Done!"))
                imgui.spacing()

                # Çıktıyı ortalamak için boşluk hesabı
                imgui.set_cursor_pos_x((imgui.get_window_width() - 120) / 2)

                if imgui.button("Close", imgui.ImVec2(120, 30)):
                    self.p.rms_calc_done = False  # Durumu sıfırla
                    imgui.close_current_popup()  # Pencereyi kapat

            imgui.end_popup()