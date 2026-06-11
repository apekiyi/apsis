import numpy as np
from imgui_bundle import imgui


class SeismicUI:
    def __init__(self, parent):
        self.p = parent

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
        """Navigasyon ve Katman butonlarını dikdörtgen gruplar içine alır."""
        draw_list = imgui.get_window_draw_list()

        # --- GRUP 1: NAVİGASYON TAKIMI ---
        imgui.begin_group()
        # < Prev SP Butonu
        if imgui.button("< Prev FFID"):
            self.p.current_sp_index = max(0, self.p.current_sp_index - 1)
            self.p.current_texture_sp = None
            self.p.sp_input_val = self.p._get_current_sp()

        imgui.same_line()
        # SP Giriş Kutusu (Textbox)
        imgui.set_next_item_width(80)
        if getattr(self.p, 'data_loaded', False) and self.p.sp_input_val == 0:
            self.p.sp_input_val = self.p._get_current_sp()

        changed, self.p.sp_input_val = imgui.input_int("##SPInput", self.p.sp_input_val, step=0, step_fast=0)
        if changed:
            if hasattr(self.p, 'sp_values') and self.p.sp_input_val in self.p.sp_values:
                self.p.current_sp_index = self.p.sp_values.index(self.p.sp_input_val)
                self.p.current_texture_sp = None

        imgui.same_line()
        # Next SP > Butonu
        if imgui.button("Next FFID >"):
            if hasattr(self.p, 'sp_values') and self.p.sp_values:
                self.p.current_sp_index = min(len(self.p.sp_values) - 1, self.p.current_sp_index + 1)
                self.p.current_texture_sp = None
                self.p.sp_input_val = self.p._get_current_sp()
        imgui.end_group()

        # Navigasyon Grubunun Etrafına Dikdörtgen Çiz
        g1_min = imgui.get_item_rect_min()
        g1_max = imgui.get_item_rect_max()
        g1_min.x -= 5;
        g1_min.y -= 5;
        g1_max.x += 5;
        g1_max.y += 5  # Padding
        draw_list.add_rect(g1_min, g1_max, imgui.get_color_u32((0.6, 0.6, 0.6, 1.0)), 4.0)

        imgui.same_line(0, 20)  # Gruplar arası mesafe

        # --- GRUP 2: KATMAN SEÇİM TAKIMI ---
        imgui.begin_group()
        if imgui.button("Density"):
            self.p.show_density = not getattr(self.p, 'show_density', True)
        imgui.same_line()
        if imgui.button("Wiggle"):
            self.p.show_wiggle = not getattr(self.p, 'show_wiggle', False)
        imgui.same_line()
        if imgui.button("Variable Area"):
            self.p.show_variable = not getattr(self.p, 'show_variable', False)
        imgui.end_group()

        # Katman Grubunun Etrafına Dikdörtgen Çiz
        g2_min = imgui.get_item_rect_min()
        g2_max = imgui.get_item_rect_max()
        g2_min.x -= 5;
        g2_min.y -= 5;
        g2_max.x += 5;
        g2_max.y += 5
        draw_list.add_rect(g2_min, g2_max, imgui.get_color_u32((0.6, 0.6, 0.6, 1.0)), 4.0)

        imgui.same_line(0, 25)

        # --- 3. GAIN SLIDER ---
        imgui.set_next_item_width(150)
        changed, self.p.gain = imgui.slider_float("Gain", getattr(self.p, 'gain', 5.0), 0.1, 50.0)

        imgui.same_line(0, 30)  # Gain'den sonra boşluk bırak

        # --- YENİ MODÜL: İŞLEM PARAMETRELERİ ---
        self.p.proc_ui.draw_processing_controls()

        imgui.spacing()
        imgui.separator()

    def draw_seismic_viewport(self):
        """Eksenlerin kenarlarındaki sıkışmış değerleri gizler."""
        left_panel_w, top_panel_h = 75.0, 30.0
        status_bar_h = 20.0

        # --- SOL ÜST KÖŞE ---
        imgui.begin_child("TopLeftCorner", imgui.ImVec2(left_panel_w, top_panel_h), False)
        if getattr(self.p, 'data_loaded', False):
            imgui.text(f"FFID:\n{self.p._get_current_sp()}")
        imgui.end_child()
        imgui.same_line()

        # --- ÜST EKSEN (RCV_NO) ---
        imgui.begin_child("TopAxis", imgui.ImVec2(0, top_panel_h), False)
        top_draw_list = imgui.get_window_draw_list()
        top_p_min = imgui.get_cursor_screen_pos()
        top_width = imgui.get_content_region_avail().x

        if getattr(self.p, 'data_loaded', False) and self.p.current_num_channels > 0:
            z = self.p.zoom_rect
            tr_min = z[0] * self.p.current_num_channels
            tr_max = z[2] * self.p.current_num_channels

            step = int(self._get_nice_ticks(tr_min, tr_max, max_ticks=10))
            start_tr = int(np.ceil(tr_min / step) * step)
            trace_indices = self.p._get_trace_indices_for_current_sp()

            for tr in range(start_tr, int(tr_max) + 1, step):
                if 0 <= tr < self.p.current_num_channels:
                    global_idx = trace_indices[tr]
                    rcv = self.p.hdr_rcv[global_idx]
                    x_pos = ((tr - tr_min) / max(0.001, tr_max - tr_min)) * top_width

                    # Kenar değerleri gizle (Görünürlüğü artırır)
                    if x_pos < 20 or x_pos > top_width - 20:
                        continue

                    text = str(rcv)
                    text_size = imgui.calc_text_size(text)
                    top_draw_list.add_text(
                        imgui.ImVec2(top_p_min.x + x_pos - text_size.x / 2,
                                     top_p_min.y + top_panel_h - text_size.y - 4),
                        imgui.get_color_u32(imgui.Col_.text), text)
        imgui.end_child()

        # --- SOL EKSEN (ZAMAN) ---
        imgui.begin_child("LeftAxis", imgui.ImVec2(left_panel_w, -status_bar_h), False)
        left_draw_list = imgui.get_window_draw_list()
        left_p_min = imgui.get_cursor_screen_pos()
        left_height = imgui.get_content_region_avail().y

        if getattr(self.p, 'data_loaded', False) and self.p.samples_per_trace > 0:
            z = self.p.zoom_rect
            interval_ms = self._get_interval_ms()
            total_time = self.p.samples_per_trace * interval_ms
            t_min, t_max = z[1] * total_time, z[3] * total_time

            max_ticks = max(2, int(left_height / 40))
            t_step = self._get_nice_ticks(t_min, t_max, max_ticks)
            start_t = np.ceil(t_min / t_step) * t_step

            t = start_t
            while t <= t_max:
                y_pos = ((t - t_min) / max(0.001, t_max - t_min)) * left_height

                # Kenar değerleri gizle
                if y_pos < 15 or y_pos > left_height - 15:
                    t += t_step;
                    continue

                text = f"{t:.0f}"
                text_size = imgui.calc_text_size(text)
                left_draw_list.add_text(
                    imgui.ImVec2(left_p_min.x + left_panel_w - text_size.x - 8, left_p_min.y + y_pos - text_size.y / 2),
                    imgui.get_color_u32(imgui.Col_.text), text)
                t += t_step
        imgui.end_child()
        imgui.same_line()

        # --- ANA VIEWPORT ---
        imgui.begin_child("SeismicViewport", imgui.ImVec2(0, -status_bar_h), True,
                          imgui.WindowFlags_.horizontal_scrollbar)
        view_w = imgui.get_content_region_avail().x
        view_h = imgui.get_content_region_avail().y

        if view_w > 10 and view_h > 10:
            z = self.p.zoom_rect
            w_rect, h_rect = max(0.001, z[2] - z[0]), max(0.001, z[3] - z[1])
            content_w, content_h = view_w / w_rect, view_h / h_rect

            if getattr(self.p, 'needs_scroll_sync', False):
                if w_rect < 1.0:
                    imgui.set_scroll_x((z[0] / (1.0 - w_rect)) * (content_w - view_w))
                else:
                    imgui.set_scroll_x(0)
                if h_rect < 1.0:
                    imgui.set_scroll_y((z[1] / (1.0 - h_rect)) * (content_h - view_h))
                else:
                    imgui.set_scroll_y(0)
                self.p.needs_scroll_sync = False
            else:
                if not self.p.is_selecting:
                    sx, sy = imgui.get_scroll_x(), imgui.get_scroll_y()
                    if content_w > view_w: z[0] = (sx / (content_w - view_w)) * (1.0 - w_rect); z[2] = z[0] + w_rect
                    if content_h > view_h: z[1] = (sy / (content_h - view_h)) * (1.0 - h_rect); z[3] = z[1] + h_rect

            self.p._resize_fbo(int(view_w), int(view_h))
            self.p._draw_to_fbo(int(view_w), int(view_h))

            start_cursor_pos = imgui.get_cursor_pos()
            imgui.set_cursor_pos(
                imgui.ImVec2(start_cursor_pos.x + imgui.get_scroll_x(), start_cursor_pos.y + imgui.get_scroll_y()))
            imgui.image(imgui.ImTextureRef(int(self.p.fbo_texture)), imgui.ImVec2(view_w, view_h), (0, 1), (1, 0))
            self.p.draw_mgr.handle_inputs(view_w, view_h)
            imgui.set_cursor_pos(start_cursor_pos)
            imgui.dummy(imgui.ImVec2(content_w, content_h))

        imgui.end_child()

        # --- STATUS BAR ---
        imgui.begin_child("StatusBar", imgui.ImVec2(0, status_bar_h), False, imgui.WindowFlags_.no_scrollbar)
        imgui.separator()

        # 1. Buraya 'real_sp' değişkenini sıfır olarak ekle
        time_ms, sample_idx, file_no, real_sp, rcv, offset, amp = 0.0, 0, 0, 0, 0, 0.0, 0.0
        if hasattr(self.p, 'mouse_real') and getattr(self.p, 'data_loaded', False):
            mx, my = self.p.mouse_real
            sample_idx = max(0, min(int(my * self.p.samples_per_trace), self.p.samples_per_trace - 1))
            time_ms = sample_idx * self._get_interval_ms()

            trace_indices = self.p._get_trace_indices_for_current_sp()
            if trace_indices.size > 0:
                local_tr = max(0, min(int(mx * self.p.current_num_channels), self.p.current_num_channels - 1))
                global_tr_idx = trace_indices[local_tr]

                # 2. Değerleri dizilerden çek
                file_no = int(self.p.hdr_sp[global_tr_idx])  # 1. sütundaki File No
                real_sp = int(self.p.hdr_real_sp[global_tr_idx])  # YENİ: 2. sütundaki gerçek SP
                rcv = int(self.p.hdr_rcv[global_tr_idx])
                offset = float(self.p.hdr_offset[global_tr_idx])
                amp = float(self.p.memmap_amp[global_tr_idx, sample_idx])

        # 3. Ekrana yazdırma kısmını yan yana olacak şekilde düzenle:
        imgui.text(f"Time: {time_ms:.1f} ms")
        imgui.same_line()
        imgui.text(f" | Sample Idx: {sample_idx}")
        imgui.same_line()
        imgui.text(f" | File No: {file_no}")  # Sistem artık buraya göre çalışıyor
        imgui.same_line()
        imgui.text(f" | SP: {real_sp}")  # YENİ: Görmek istediğin orijinal SP_NO
        imgui.same_line()
        imgui.text(f" | RCV: {rcv}")
        imgui.same_line()
        imgui.text(f" | Offset: {offset:.1f} m")
        imgui.same_line()
        imgui.text(f" | Amp: {amp:.4f}")

        imgui.end_child()