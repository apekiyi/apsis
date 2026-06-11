import numpy as np
import pandas as pd
from imgui_bundle import imgui


class SeismicUI:
    def __init__(self, parent):
        self.p = parent

        # TraceViewer başlatılırken eklenebilir
        self.filter_dead = True
        self.filter_weak = True
        self.filter_noisy = True
        self.filter_spike = True

    def _get_nice_ticks(self, min_val, max_val, max_ticks):
        """Eksenlerdeki sayıların (10, 20, 50, 100 vb.) okunaklı olmasını sağlar."""
        range_val = max_val - min_val
        if range_val <= 0: return 1.0
        raw_step = range_val / max_ticks

        magnitude = 10 ** int(np.floor(np.log10(raw_step)))
        norm_step = raw_step / magnitude

        if norm_step < 1.5:
            step = 1 * magnitude
        elif norm_step < 3:
            step = 2 * magnitude
        elif norm_step < 7:
            step = 5 * magnitude
        else:
            step = 10 * magnitude

        return max(1.0, step)

    def _get_interval_ms(self):
        """Örnekleme aralığını milisaniyeye (ms) çevirir."""
        interval = getattr(self.p, 'sample_interval', 2.0)
        if interval >= 10.0:
            return interval / 1000.0
        elif interval < 1.0:
            return interval * 1000.0
        return interval

    def draw_toolbar(self):
        draw_list = imgui.get_window_draw_list()

        def draw_group_box(pad=6, color=(0.4, 0.4, 0.4, 1.0)):
            b_min = imgui.get_item_rect_min()
            b_max = imgui.get_item_rect_max()
            draw_list.add_rect(
                imgui.ImVec2(b_min.x - pad, b_min.y - pad),
                imgui.ImVec2(b_max.x + pad, b_max.y + pad),
                imgui.get_color_u32(color),
                4.0,
                0,
                1.5
            )

        # =========================================================
        # GROUP 1 - RCV NAVIGATION
        # =========================================================
        imgui.begin_group()

        if not hasattr(self.p, "rcv_input_text"):
            self.p.rcv_input_text = str(getattr(self.p, "sp_input_val", 0))

        if imgui.button("< Prev RCV"):
            self.p.current_sp_index = max(0, self.p.current_sp_index - 1)
            self.p.current_texture_sp = None
            self.p.sp_input_val = self.p._get_current_sp()
            self.p.rcv_input_text = str(self.p.sp_input_val)

        imgui.same_line()

        imgui.text("RCV")
        imgui.same_line()

        imgui.set_next_item_width(80)
        enter_rcv, self.p.rcv_input_text = imgui.input_text(
            "##RCVInput",
            self.p.rcv_input_text,
            flags=imgui.InputTextFlags_.enter_returns_true
        )

        if enter_rcv:
            try:
                new_rcv = int(self.p.rcv_input_text)
                if hasattr(self.p, "sp_values") and new_rcv in self.p.sp_values:
                    self.p.sp_input_val = new_rcv
                    self.p.current_sp_index = self.p.sp_values.index(new_rcv)
                    self.p.current_texture_sp = None
                    self.p.needs_scroll_sync = True
                else:
                    self.p.rcv_input_text = str(self.p._get_current_sp())
            except ValueError:
                self.p.rcv_input_text = str(self.p._get_current_sp())

        imgui.same_line()

        if imgui.button("Next RCV >"):
            if hasattr(self.p, "sp_values") and self.p.sp_values:
                self.p.current_sp_index = min(
                    len(self.p.sp_values) - 1,
                    self.p.current_sp_index + 1
                )
                self.p.current_texture_sp = None
                self.p.sp_input_val = self.p._get_current_sp()
                self.p.rcv_input_text = str(self.p.sp_input_val)

        imgui.end_group()
        draw_group_box()

        imgui.same_line(0, 18)

        # =========================================================
        # GROUP 2 - DISPLAY MODES
        # =========================================================
        imgui.begin_group()

        if imgui.button("Density"):
            self.p.show_density = not self.p.show_density

        imgui.same_line()

        if imgui.button("Wiggle"):
            self.p.show_wiggle = not self.p.show_wiggle

        imgui.same_line()

        if imgui.button("Variable"):
            self.p.show_variable = not self.p.show_variable

        imgui.end_group()
        draw_group_box()

        imgui.same_line(0, 18)

        # =========================================================
        # GROUP 3 - GAIN
        # =========================================================
        imgui.begin_group()

        imgui.text("Gain")
        imgui.same_line()
        imgui.set_next_item_width(120)
        _, self.p.gain = imgui.slider_float(
            "##GainSlider",
            self.p.gain,
            0.1,
            50.0
        )

        imgui.end_group()
        draw_group_box()

        imgui.same_line(0, 18)

        # =========================================================
        # GROUP 4 - WINDOW SIZE
        # =========================================================
        imgui.begin_group()

        if not hasattr(self.p, "window_input_text"):
            self.p.window_input_text = str(int(getattr(self.p, "window", 3)))

        imgui.text("Window Size")
        imgui.same_line()

        imgui.set_next_item_width(60)
        enter_window, self.p.window_input_text = imgui.input_text(
            "##WindowSizeInput",
            self.p.window_input_text,
            flags=imgui.InputTextFlags_.enter_returns_true
        )

        if enter_window:
            try:
                new_window = max(1, int(self.p.window_input_text))

                if new_window % 2 == 0:
                    new_window += 1

                self.p.window = new_window
                self.p.window_input_text = str(new_window)

                self.p.current_texture_sp = None
                self.p.needs_scroll_sync = True

            except ValueError:
                self.p.window_input_text = str(int(getattr(self.p, "window", 3)))

        imgui.end_group()
        draw_group_box(color=(0.45, 0.45, 0.65, 1.0))

        imgui.same_line(0, 18)

        # =========================================================
        # GROUP 5 - ANALYSIS BUTTONS (ARTIK KATEGORİ YOLLUYORUZ)
        # =========================================================
        imgui.begin_group()

        imgui.push_style_color(imgui.Col_.button, (0.8, 0.1, 0.1, 1.0))
        if imgui.button("Dead"):
            self.p.current_filter_mode = "Dead"
            self._refresh_analysis_list("Dead")
        imgui.pop_style_color()

        imgui.same_line()

        imgui.push_style_color(imgui.Col_.button, (0.6, 0.6, 0.6, 1.0))
        if imgui.button("Weak"):
            self.p.current_filter_mode = "Weak"
            self._refresh_analysis_list("Weak")
        imgui.pop_style_color()

        imgui.same_line()

        imgui.push_style_color(imgui.Col_.button, (0.9, 0.9, 0.0, 1.0))
        imgui.push_style_color(imgui.Col_.text, (0.0, 0.0, 0.0, 1.0))
        if imgui.button("Noise"):
            self.p.current_filter_mode = "Noise"
            self._refresh_analysis_list("Noisy")
        imgui.pop_style_color(2)

        imgui.same_line()

        imgui.push_style_color(imgui.Col_.button, (0.1, 0.7, 0.1, 1.0))
        if imgui.button("Spike"):
            self.p.current_filter_mode = "Spike"
            self._refresh_analysis_list("Spike")
        imgui.pop_style_color()

        imgui.end_group()
        draw_group_box(color=(0.45, 0.45, 0.45, 1.0))

        imgui.spacing()
        imgui.separator()

    def draw_seismic_viewport(self):
        """
        Sismik görüntüleme alanını, zaman eksenini ve sağ analiz panelini çizer.
        """
        # Panel boyut tanımlamaları
        left_panel_w, top_panel_h = 75.0, 30.0
        status_bar_h = 20.0
        right_margin_w = 180.0  # Sağ panel genişliği

        # --- 1. ÜST SATIR (SOL ÜST KÖŞE + ÜST EKSEN) ---
        imgui.begin_child("TopRow", imgui.ImVec2(0, top_panel_h), False)

        # Sol Üst Köşe: Aktif RCV Bilgisi
        imgui.begin_child("TopLeftCorner", imgui.ImVec2(left_panel_w, top_panel_h), False)
        if getattr(self.p, 'data_loaded', False):
            imgui.text(f"RCV:\n{self.p._get_current_sp()}")
        imgui.end_child()

        imgui.same_line()

        # Üst Eksen: Kanal Numaraları (RCV_NO)
        top_axis_w = imgui.get_content_region_avail().x - right_margin_w
        imgui.begin_child("TopAxis", imgui.ImVec2(top_axis_w, top_panel_h), False)
        top_draw_list = imgui.get_window_draw_list()
        top_p_min = imgui.get_cursor_screen_pos()
        top_w = imgui.get_content_region_avail().x

        if getattr(self.p, 'data_loaded', False) and self.p.current_num_channels > 0:
            z = self.p.zoom_rect
            tr_min, tr_max = z[0] * self.p.current_num_channels, z[2] * self.p.current_num_channels
            step = int(self._get_nice_ticks(tr_min, tr_max, 10))
            start_tr = int(np.ceil(tr_min / step) * step)
            trace_indices = self.p._get_trace_indices_for_current_sp()

            for tr in range(start_tr, int(tr_max) + 1, step):
                if 0 <= tr < self.p.current_num_channels:
                    rcv = self.p.hdr_rcv[trace_indices[tr]]
                    x_pos = ((tr - tr_min) / max(0.001, tr_max - tr_min)) * top_w
                    if 20 < x_pos < top_w - 20:
                        txt = str(rcv)
                        t_size = imgui.calc_text_size(txt)
                        top_draw_list.add_text(imgui.ImVec2(top_p_min.x + x_pos - t_size.x / 2, top_p_min.y + 5),
                                               imgui.get_color_u32(imgui.Col_.text), txt)
        imgui.end_child()
        imgui.end_child()

        # --- 2. ORTA SATIR (ZAMAN EKSENİ + SİSMİK + SAĞ LİSTE) ---
        middle_height = -status_bar_h

        # SOL EKSEN: Zaman (ms) Değerleri
        imgui.begin_child("LeftAxis", imgui.ImVec2(left_panel_w, middle_height), False)
        left_draw_list = imgui.get_window_draw_list()
        left_p_min = imgui.get_cursor_screen_pos()
        left_h = imgui.get_content_region_avail().y

        if getattr(self.p, 'data_loaded', False) and self.p.samples_per_trace > 0:
            z = self.p.zoom_rect
            dt = self._get_interval_ms()

            t_min = z[1] * self.p.samples_per_trace * dt
            t_max = z[3] * self.p.samples_per_trace * dt

            step = self._get_nice_ticks(t_min, t_max, 15)
            start_t = np.ceil(t_min / step) * step

            for t in np.arange(start_t, t_max + 1, step):
                y_pos = ((t - t_min) / max(0.001, t_max - t_min)) * left_h
                if 5 < y_pos < left_h - 5:
                    txt = f"{int(t)}"
                    t_size = imgui.calc_text_size(txt)
                    left_draw_list.add_text(
                        imgui.ImVec2(left_p_min.x + left_panel_w - t_size.x - 10, left_p_min.y + y_pos - t_size.y / 2),
                        imgui.get_color_u32(imgui.Col_.text), txt
                    )
                    left_draw_list.add_line(
                        imgui.ImVec2(left_p_min.x + left_panel_w - 5, left_p_min.y + y_pos),
                        imgui.ImVec2(left_p_min.x + left_panel_w, left_p_min.y + y_pos),
                        imgui.get_color_u32(imgui.Col_.text)
                    )
        imgui.end_child()

        imgui.same_line()

        # ANA VİEWPORT: Sismik Çizim Alanı
        viewport_w = imgui.get_content_region_avail().x - right_margin_w
        imgui.begin_child("SeismicViewport", imgui.ImVec2(viewport_w, middle_height), True,
                          imgui.WindowFlags_.horizontal_scrollbar)

        view_w = imgui.get_content_region_avail().x
        view_h = imgui.get_content_region_avail().y

        if view_w > 10 and view_h > 10:
            z = self.p.zoom_rect
            w_rect, h_rect = max(0.001, z[2] - z[0]), max(0.001, z[3] - z[1])
            content_w, content_h = view_w / w_rect, view_h / h_rect

            if getattr(self.p, 'needs_scroll_sync', False):
                imgui.set_scroll_x((z[0] / (1.0 - w_rect)) * (content_w - view_w) if w_rect < 1.0 else 0)
                imgui.set_scroll_y((z[1] / (1.0 - h_rect)) * (content_h - view_h) if h_rect < 1.0 else 0)
                self.p.needs_scroll_sync = False
            else:
                if not self.p.is_selecting:
                    sx, sy = imgui.get_scroll_x(), imgui.get_scroll_y()
                    if content_w > view_w: z[0] = (sx / (content_w - view_w)) * (1.0 - w_rect); z[2] = z[0] + w_rect
                    if content_h > view_h: z[1] = (sy / (content_h - view_h)) * (1.0 - h_rect); z[3] = z[1] + h_rect

            self.p._resize_fbo(int(view_w), int(view_h))
            self.p._draw_to_fbo(int(view_w), int(view_h))

            curr_pos = imgui.get_cursor_pos()
            imgui.set_cursor_pos(imgui.ImVec2(curr_pos.x + imgui.get_scroll_x(), curr_pos.y + imgui.get_scroll_y()))
            imgui.image(imgui.ImTextureRef(int(self.p.fbo_texture)), imgui.ImVec2(view_w, view_h), (0, 1), (1, 0))
            self.p.draw_mgr.handle_inputs(view_w, view_h)
            imgui.set_cursor_pos(curr_pos)
            imgui.dummy(imgui.ImVec2(content_w, content_h))
        imgui.end_child()

        # SAĞ PANEL: Analiz Sonuç Listesi (YENİ SİSTEM)
        imgui.same_line()
        imgui.begin_child("RightControlPanel", imgui.ImVec2(right_margin_w, middle_height), True)
        imgui.text_colored((0.4, 0.7, 1.0, 1.0), f"{getattr(self.p, 'current_filter_mode', 'Analysis')}")
        imgui.separator()

        if imgui.begin_list_box("##AnalysisList", imgui.ImVec2(-1, -1)):
            for item in getattr(self.p, 'filtered_results', []):
                rcv = item['rcv']
                # Kanala tıklandığında sismik ekranı oraya odakla
                if imgui.selectable(f"{item['display']}", self.p.current_texture_sp == rcv)[0]:
                    if rcv in self.p.sp_values:
                        self.p.current_sp_index = self.p.sp_values.index(rcv)
                        self.p.current_texture_sp = None
            imgui.end_list_box()
        imgui.end_child()

        # --- 3. STATUS BAR ---
        imgui.begin_child("StatusBar", imgui.ImVec2(0, status_bar_h), False)
        imgui.separator()
        if getattr(self.p, 'data_loaded', False):
            imgui.text(f"Samples: {self.p.samples_per_trace} | Traces: {self.p.total_traces} | Gain: {self.p.gain:.1f}")
        imgui.end_child()

    def _load_analysis_files(self):
        """master_channels.dat dosyasını tarar ve rcv_no bazlı label ataması yapar."""
        results = {}
        path = self.p.data_mgr.find_file(["master_channels.dat"])

        if path:
            try:
                df = pd.read_csv(path, sep='\t')
                for _, row in df.iterrows():
                    rcv = int(row['RCV_NO'])
                    cat = str(row['CATEGORY'])

                    if cat != 'Normal':
                        # D, W, N veya S harflerini atar
                        char = cat[0].upper()
                        results[rcv] = {"label": char, "checked": True}
            except Exception as e:
                print(f"master_channels.dat okunurken hata oluştu: {e}")

        self.p.analysis_results = results

    def _refresh_analysis_list(self, category):
        """
        Butonlara tıklandığında master_channels.dat dosyasını okur,
        ilgili kategoriyi çeker, sıralar ve listeyi (filtered_results) günceller.
        """
        self.p.filtered_results = []
        path = self.p.data_mgr.find_file(["master_channels.dat"])

        if not path:
            print("Uyarı: master_channels.dat dosyası bulunamadı. Lütfen önce COMPUTE ALL yapın.")
            return

        try:
            df = pd.read_csv(path, sep='\t')

            # İstediğimiz kategoriye göre tabloyu filtrele
            filtered_df = df[df['CATEGORY'] == category].copy()

            if filtered_df.empty:
                return

            results = []

            # Verileri listeye uygun sözlük yapısına çevir
            for _, row in filtered_df.iterrows():
                rcv_no = int(row['RCV_NO'])
                display_text = f"CH: {rcv_no}"
                score = None

                if category == "Weak":
                    score = row['WEAK_Z_TOTAL']
                    if pd.notna(score): display_text += f" | S: {score:.2f}"
                elif category == "Noisy":
                    score = row['NOISY_Z_TOTAL']
                    if pd.notna(score): display_text += f" | S: {score:.2f}"
                elif category == "Spike":
                    score = row['SPIKE_SCORE']
                    if pd.notna(score): display_text += f" | S: {score:.2f}"

                results.append({
                    "rcv": rcv_no,
                    "display": display_text,
                    "score": score if pd.notna(score) else 0.0
                })

            # İstenen kurallara göre sıralama
            if category == "Weak":
                results.sort(key=lambda x: x['score'], reverse=False)  # Küçükten büyüğe
            elif category in ["Noisy", "Spike"]:
                results.sort(key=lambda x: x['score'], reverse=True)  # Büyükten küçüğe
            else:
                # Dead kanallar (RCV_NO sırasıyla)
                results.sort(key=lambda x: x['rcv'])

            self.p.filtered_results = results

        except Exception as e:
            print(f"Hata: master_channels.dat okunurken bir problem oluştu: {e}")