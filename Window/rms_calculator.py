import numpy as np
import os
from pathlib import Path


# ==============================================================================
# 1. YAPI: TOPLU HESAPLAMA (RMS & KURTOSIS) VE TEK DOSYAYA KAYDETME
# ==============================================================================
def compute_and_save_rms(
        sp_arr, rcv_arr, offset_arr, depth_arr, amp_memmap,
        interval_ms, samples_per_trace,
        offset_limit, velocity,
        a_start, a_end, b_start, b_end, d_start, d_end,
        out_folder, progress_callback=None, completion_callback=None
):
    """
    Tüm sismik veriyi tarayarak pencerelere göre RMS ve Kurtosis değerlerini hesaplar.
    Above ve Below pencereleri için hiperbolik NMO (tx) matematiği entegre edilmiştir.
    """
    try:
        if not os.path.exists(out_folder):
            os.makedirs(out_folder)

        num_traces = len(sp_arr)
        total_time_ms = samples_per_trace * interval_ms
        V = max(1.0, velocity)

        rms_above = np.zeros(num_traces, dtype=np.float32)
        rms_below = np.zeros(num_traces, dtype=np.float32)
        rms_deep = np.zeros(num_traces, dtype=np.float32)
        kurt_above = np.zeros(num_traces, dtype=np.float32)
        kurt_deep = np.zeros(num_traces, dtype=np.float32)

        unique_sps = np.unique(sp_arr)
        total_sps = len(unique_sps)

        for idx, sp in enumerate(unique_sps):
            g_indices = np.where(sp_arr == sp)[0]
            if g_indices.size == 0:
                continue

            for g_idx in g_indices:
                offset = abs(float(offset_arr[g_idx]))
                depth = float(depth_arr[g_idx])  # Artık depth_arr kullanılıyor

                # --- HİPERBOLİK NMO MATEMATİĞİ (tx) ---
                t0 = (2.0 * depth) / V
                tx_ms = np.sqrt(t0 ** 2 + (offset / V) ** 2) * 1000.0

                trace_data = amp_memmap[g_idx, :]

                # --- 1. ABOVE WINDOW (draw.py ile birebir aynı sınırlar) ---
                end_ms_a = tx_ms - a_end
                start_ms_a = (t0 * 1000.0) - a_start

                # Ters dönme ve eksiye düşme kontrolleri
                if start_ms_a > end_ms_a: start_ms_a = end_ms_a
                if start_ms_a < 0: start_ms_a = 0.0
                if end_ms_a <= start_ms_a: end_ms_a = tx_ms

                a_s = max(0, min(samples_per_trace - 1, int(round(start_ms_a / interval_ms))))
                a_e = max(0, min(samples_per_trace, int(round(end_ms_a / interval_ms))))

                if a_e > a_s:
                    win_a = trace_data[a_s:a_e]
                    if win_a.size > 0:
                        rms_above[g_idx] = np.sqrt(np.mean(np.square(win_a)))
                        var_a = np.var(win_a)
                        if var_a > 1e-10:
                            kurt_above[g_idx] = np.mean((win_a - np.mean(win_a)) ** 4) / (var_a ** 2)

                # --- 2. BELOW WINDOW (draw.py ile birebir aynı sınırlar) ---
                y_top_ms_b = tx_ms + b_start
                y_bot_ms_b = tx_ms + b_end

                b_s = max(0, min(samples_per_trace - 1, int(round(y_top_ms_b / interval_ms))))
                b_e = max(0, min(samples_per_trace, int(round(y_bot_ms_b / interval_ms))))

                if b_e > b_s:
                    win_b = trace_data[b_s:b_e]
                    if win_b.size > 0:
                        rms_below[g_idx] = np.sqrt(np.mean(np.square(win_b)))

                # --- 3. DEEP WINDOW (Sabit kalıyor, dipten hesaplanıyor) ---
                y_top_ms_d = total_time_ms - max(d_start, d_end)
                y_bot_ms_d = total_time_ms - min(d_start, d_end)

                d_s = max(0, min(samples_per_trace - 1, int(round(y_top_ms_d / interval_ms))))
                d_e = max(0, min(samples_per_trace, int(round(y_bot_ms_d / interval_ms))))

                if d_e > d_s:
                    win_d = trace_data[d_s:d_e]
                    if win_d.size > 0:
                        rms_deep[g_idx] = np.sqrt(np.mean(np.square(win_d)))
                        var_d = np.var(win_d)
                        if var_d > 1e-10:
                            kurt_deep[g_idx] = np.mean((win_d - np.mean(win_d)) ** 4) / (var_d ** 2)

            if progress_callback:
                progress_callback(float(idx + 1) / total_sps)

        # ÇIKTI BÖLÜMÜ
        combined_matrix = np.column_stack((
            sp_arr, rcv_arr, rms_above, rms_below, rms_deep, kurt_above, kurt_deep
        ))

        header_text = "FILE_NO RCV_NO RMS_ABOVE RMS_BELOW RMS_DEEP KURT_ABOVE KURT_DEEP"
        fmt_string = "%d %d %.6f %.6f %.6f %.6f %.6f"

        output_file_path = Path(out_folder) / "rms.dat"
        np.savetxt(output_file_path, combined_matrix, fmt=fmt_string, header=header_text, comments='')

        if completion_callback:
            completion_callback(True, f"Successfully saved to:\n{output_file_path}")

    except Exception as e:
        if completion_callback:
            completion_callback(False, f"Error during computation:\n{str(e)}")


# ==============================================================================
# 2. YAPI: ANLIK EKRAN GRAFİĞİ İÇİN HESAPLAMA SINIFI (RMSViewer Entegrasyonu)
# ==============================================================================
class RMSCalculator:
    def __init__(self, parent):
        self.p = parent

    def calculate_rms_for_current_sp(self):
        """Aktif File No (FFID) için anlık ekrana çizilecek RMS genlik hesaplamalarını (NMO ile) yapar."""
        if not getattr(self.p, 'data_loaded', False) or getattr(self.p, 'current_texture_sp', None) is None:
            return None

        current_file_no = self.p.current_texture_sp
        idx = np.where(self.p.hdr_sp == current_file_no)[0]
        if idx.size == 0:
            return None

        shot_data = np.asarray(self.p.memmap_amp[idx, :], dtype=np.float32)
        num_channels = shot_data.shape[0]

        dt_sec = getattr(self.p, 'sample_interval', 2.0) / 1000.0
        samples_per_trace = getattr(self.p, 'samples_per_trace', shot_data.shape[1])

        velocity = max(1.0, getattr(self.p, 'proc_velocity', 1500.0))
        t_above_start = getattr(self.p, 'proc_above_start', 400.0)
        t_above_end = getattr(self.p, 'proc_above_end', 100.0)
        t_below_start = getattr(self.p, 'proc_below_start', 300.0)
        t_below_end = getattr(self.p, 'proc_below_end', 800.0)
        t_deep_start = getattr(self.p, 'proc_deep_start', 500.0)
        t_deep_end = getattr(self.p, 'proc_deep_end', 1000.0)

        rms_above = np.zeros(num_channels, dtype=np.float32)
        rms_below = np.zeros(num_channels, dtype=np.float32)
        rms_deep = np.zeros(num_channels, dtype=np.float32)

        for i in range(num_channels):
            global_idx = idx[i]
            offset = abs(float(self.p.hdr_offset[global_idx])) if hasattr(self.p, 'hdr_offset') else 0.0
            depth = float(self.p.hdr_rcv_depth[global_idx]) if hasattr(self.p, 'hdr_rcv_depth') else 0.0

            # --- HİPERBOLİK NMO MATEMATİĞİ (tx) ---
            t0 = (2.0 * depth) / velocity
            tx_ms = np.sqrt(t0 ** 2 + (offset / velocity) ** 2) * 1000.0

            # 1. Pencere: Above (draw.py ile senkronize)
            end_ms_above = tx_ms - t_above_end
            start_ms_above = (t0 * 1000.0) - t_above_start

            if start_ms_above > end_ms_above: start_ms_above = end_ms_above
            if start_ms_above < 0: start_ms_above = 0.0
            if end_ms_above <= start_ms_above: end_ms_above = tx_ms

            idx_start_above = max(0, int(start_ms_above / (dt_sec * 1000.0)))
            idx_end_above = max(0, int(end_ms_above / (dt_sec * 1000.0)))

            if idx_end_above > idx_start_above:
                w_data = shot_data[i, idx_start_above:idx_end_above]
                if w_data.size > 0:
                    rms_above[i] = np.sqrt(np.mean(w_data ** 2))

            # 2. Pencere: Below (draw.py ile senkronize)
            start_ms_below = tx_ms + t_below_start
            end_ms_below = tx_ms + t_below_end

            idx_start_below = max(0, int(start_ms_below / (dt_sec * 1000.0)))
            idx_end_below = max(0, int(end_ms_below / (dt_sec * 1000.0)))

            if idx_end_below > idx_start_below:
                w_data = shot_data[i, idx_start_below:idx_end_below]
                if w_data.size > 0:
                    rms_below[i] = np.sqrt(np.mean(w_data ** 2))

            # 3. Pencere: Deep (Emniyetli Sabit Pencere)
            total_time_ms = samples_per_trace * (dt_sec * 1000.0)
            y_top_ms_d = total_time_ms - max(t_deep_start, t_deep_end)
            y_bot_ms_d = total_time_ms - min(t_deep_start, t_deep_end)

            idx_start_deep = max(0, int(y_top_ms_d / (dt_sec * 1000.0)))
            idx_end_deep = max(0, int(y_bot_ms_d / (dt_sec * 1000.0)))

            if idx_end_deep > idx_start_deep:
                w_data = shot_data[i, idx_start_deep:idx_end_deep]
                if w_data.size > 0:
                    rms_deep[i] = np.sqrt(np.mean(w_data ** 2))

        return {"rms_above": rms_above, "rms_below": rms_below, "rms_deep": rms_deep}