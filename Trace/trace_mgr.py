import numpy as np
from pathlib import Path


class SeismicDataManager:
    def __init__(self, parent):
        self.p = parent  # Viewer sınıfına erişim için



        # Değişken Başlatma
        self.p.initialized = False
        self.p.data_loaded = False
        self.p.density_program = None
        self.p.wiggle_program = None
        self.p.fill_program = None
        self.p.quad_vao = None
        self.p.quad_vbo = None
        self.p.empty_vao = None
        self.p.fbo = None
        self.p.fbo_texture = None
        self.p.fbo_width = 0
        self.p.fbo_height = 0
        self.p.seismic_texture = None
        self.p.hdr_path = None
        self.p.info_path = None
        self.p.amp_path = None
        self.p.samples_per_trace = 0
        self.p.sample_interval = 0.0
        self.p.total_traces = 0
        self.p.hdr_sp = None
        self.p.hdr_rcv = None
        self.p.sp_values = []
        self.p.current_sp_index = 0
        self.p.current_texture_sp = None
        self.p.current_num_channels = 0
        self.p.current_max_amp = 1.0
        self.p.memmap_amp = None
        self.p.hdr_offset = None

        # Görünüm Ayarları
        self.p.show_density = True
        self.p.show_wiggle = False
        self.p.show_variable = False
        self.p.left_margin = 50
        self.p.top_margin = 50
        self.p.right_margin = 30
        self.p.bottom_margin = 30
        self.p.gain = 5.0
        self.p.line_width = 1.0
        self.p.fill_mode = 1
        self.p.window = 3

        # data_manager.py içindeki __init__ metoduna ekle:
        self.p.zoom_rect = [0, 0, 1, 1]  # [x_min, y_min, x_max, y_max] (0.0 - 1.0 arası oran)
        self.p.scroll_x = 0.0
        self.p.scroll_y = 0.0
        self.p.is_selecting = False
        self.p.selection_start = (0, 0)
        self.p.selection_end = (0, 0)

    def find_file(self, possible_names):
        base = Path(__file__).resolve().parent.parent
        search_dirs = [base, base / "OUTPUT1", base / "OUTPUT", base / "out"]
        for folder in search_dirs:
            if not folder.exists(): continue
            for name in possible_names:
                p = folder / name
                if p.exists(): return p
            dat_files = list(folder.glob("*.dat"))
            for name in possible_names:
                key = name.lower().replace(".dat", "")
                for p in dat_files:
                    if key in p.name.lower(): return p
        return None

    def parse_info(self, path):
        vals = {}
        with open(path, "r", encoding="utf8", errors="ignore") as f:
            for line in f:
                if ":" not in line: continue
                k, v = line.split(":", 1)
                try:
                    vals[k.strip()] = float(v.strip()) if "." in v else int(v.strip())
                except:
                    vals[k.strip()] = v.strip()
        self.p.samples_per_trace = int(vals.get("Samples_Per_Trace", 8501))
        self.p.sample_interval = float(vals.get("Sample_Interval", 0.001))
        self.p.total_traces = int(vals.get("Total_Traces_Sum", 0))

    def load_hdr(self, path):
        with open(path, "r", encoding="utf8", errors="ignore") as f:
            header = f.readline().replace("#", "").split()
        cols = [c.upper() for c in header]

        # Sütun indislerini bulma
        sp_col = cols.index("SP_NO") if "SP_NO" in cols else cols.index("SP_NUMBER")
        rcv_col = cols.index("RCV_NO")
        off_col = cols.index("OFFSET") if "OFFSET" in cols else -1
        depth_col = cols.index("RCV_DEPTH") if "RCV_DEPTH" in cols else -1

        use_cols = [sp_col, rcv_col]
        if off_col != -1: use_cols.append(off_col)
        if depth_col != -1: use_cols.append(depth_col)

        arr = np.loadtxt(path, skiprows=1, usecols=use_cols, dtype=np.float32)
        if arr.ndim == 1: arr = arr.reshape(1, -1)

        self.p.hdr_sp = arr[:, 0].astype(np.int64)
        self.p.hdr_rcv = arr[:, 1].astype(np.int64)

        curr_idx = 2
        if off_col != -1:
            self.p.hdr_offset = arr[:, curr_idx]
            curr_idx += 1
        else:
            self.p.hdr_offset = np.zeros_like(self.p.hdr_sp)

        if depth_col != -1:
            self.p.hdr_rcv_depth = arr[:, curr_idx]
        else:
            self.p.hdr_rcv_depth = np.zeros_like(self.p.hdr_sp)

        # DEĞİŞİKLİK: Artık sp_values yerine rcv_values kullanıyoruz (İsim değişmedi ama içerik RCV)
        self.p.sp_values = np.unique(self.p.hdr_rcv).tolist()

    def load_project_files(self):
        if self.p.data_loaded: return
        self.p.hdr_path = self.find_file(["hdr.dat", "hdr(8).dat"])
        self.p.info_path = self.find_file(["info.dat", "info(3).dat"])
        self.p.amp_path = self.find_file(["amp.dat"])
        if not all([self.p.hdr_path, self.p.info_path, self.p.amp_path]):
            raise RuntimeError("Proje dosyaları bulunamadı!")
        self.parse_info(self.p.info_path)
        self.load_hdr(self.p.hdr_path)
        if self.p.total_traces <= 0: self.p.total_traces = len(self.p.hdr_sp)
        self.p.memmap_amp = np.memmap(self.p.amp_path, dtype=np.float32, mode="r",
                                      shape=(self.p.total_traces, self.p.samples_per_trace))
        self.p.data_loaded = True

    def get_current_sp(self):
        """
        İsim aynı kalsa da artık seçili olan MERKEZ RCV_NO değerini döndürür.
        """
        if not self.p.sp_values: return None
        self.p.current_sp_index = max(0, min(self.p.current_sp_index, len(self.p.sp_values) - 1))
        return self.p.sp_values[self.p.current_sp_index]

    def get_trace_indices_for_current_sp(self):
        """
        Seçili RCV_NO ve window parametresine göre komşu kanalların indislerini toplar.
        """
        center_rcv = self.get_current_sp()
        if center_rcv is None: return np.array([])

        # Pencere hesaplama (Örn: window=3 ise merkez 5 -> 4, 5, 6)
        half_win = self.p.window // 2

        # sp_values içinde mevcut olan komşu RCV değerlerini buluyoruz
        # Bu sayede listede olmayan bir RCV (örn: 4 yoksa) hata almayız
        start_idx = max(0, self.p.current_sp_index - half_win)
        end_idx = min(len(self.p.sp_values), start_idx + self.p.window)

        # Eğer sona dayandıysak pencereyi geriye doğru kaydırarak boyutu koru
        if end_idx - start_idx < self.p.window:
            start_idx = max(0, end_idx - self.p.window)

        target_rcvs = self.p.sp_values[start_idx:end_idx]

        all_indices = []
        for rcv in target_rcvs:
            # Her bir RCV için ilgili trace indislerini bul
            idx = np.where(self.p.hdr_rcv == rcv)[0]
            if idx.size > 0:
                # Kendi içinde SP_NO'ya göre sırala (amp.dat ile uyum için)
                order = np.argsort(self.p.hdr_sp[idx])
                all_indices.append(idx[order])

        if not all_indices:
            return np.array([])

        # Tüm seçili kanalların indislerini tek bir dizide birleştir
        return np.concatenate(all_indices)