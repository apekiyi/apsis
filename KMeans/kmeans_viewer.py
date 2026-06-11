import os
import numpy as np
import pandas as pd
from imgui_bundle import imgui, implot

# Orkestra şefi importumuz (Diğer modüller compute.py'den çağrılıyor)
try:
    from KMeans.compute import run_master_analysis
except ImportError:
    from compute import run_master_analysis


class KMeansViewer:
    def __init__(self, app_instance=None):
        self.app = app_instance
        self.active_operation = None

        self.df_results = None
        self.master_df = None
        self.optimal_k = None
        self.silhouette_scores = {}

        self.hovered_info = "Status: Mouse grafiğin üzerinde değil"
        self.error_msg = None

        # Popup tetikleyicileri
        self.popup_open_flag = False
        self.popup_title = ""

    def _prepare_popup_data(self, stage_name):
        """COMPUTE ALL'dan çıkan silhouette skorlarını dialog box için hazırlar."""
        base_dir = os.path.dirname(os.path.abspath(__file__))
        project_dir = os.path.dirname(base_dir)
        sil_path = os.path.join(project_dir, "OUTPUT", "silhouette_scores.dat")

        try:
            sil_df = pd.read_csv(sil_path, sep='\t')
            # İstenen aşamanın (DEAD, WEAK, NOISY) skorlarını filtrele
            stage_sil = sil_df[sil_df['STAGE'] == stage_name]
            self.silhouette_scores = dict(zip(stage_sil['K'], stage_sil['SCORE']))
            # En yüksek skora sahip k değerini bul
            self.optimal_k = int(stage_sil.loc[stage_sil['SCORE'].idxmax()]['K'])
        except Exception as e:
            self.silhouette_scores = {2: 0}
            self.optimal_k = 2

    def draw_kmeans_content(self, width, height):
        # --- ÜST BAR (Menü / Butonlar) ---
        imgui.begin_child("KMeansTopBar", (width, 60), True)
        imgui.dummy((0, 5))
        btn_size = (120, 35)

        imgui.push_style_color(imgui.Col_.button, (0.2, 0.6, 0.2, 1.0))
        imgui.push_style_color(imgui.Col_.button_hovered, (0.3, 0.8, 0.3, 1.0))
        if imgui.button("COMPUTE ALL", btn_size):
            self.active_operation = "ComputeAll"
            self.master_df, self.error_msg = run_master_analysis()
        imgui.pop_style_color(2)

        imgui.same_line()
        imgui.text("  |  ")
        imgui.same_line()

        # BAD TRACE (DEAD) BUTONU
        if imgui.button("Bad Trace", btn_size):
            self.active_operation = "Bad Trace"
            if self.master_df is not None:
                self._prepare_popup_data('DEAD')
                self.popup_title = "Bad Trace (Dead Channel) Analysis"
                self.popup_open_flag = True
            else:
                self.error_msg = "[HATA] Grafiği çizmek için önce 'COMPUTE ALL' yapmalısınız."

        imgui.same_line()

        # WEAK BUTONU
        if imgui.button("Weak", btn_size):
            self.active_operation = "Weak"
            if self.master_df is not None:
                self._prepare_popup_data('WEAK')
                self.popup_title = "Weak Channel Analysis"
                self.popup_open_flag = True
            else:
                self.error_msg = "[HATA] Grafiği çizmek için önce 'COMPUTE ALL' yapmalısınız."

        imgui.same_line()

        # NOISY BUTONU
        if imgui.button("Noise", btn_size):
            self.active_operation = "Noisy"
            if self.master_df is not None:
                self._prepare_popup_data('NOISY')
                self.popup_title = "Noisy Channel Analysis"
                self.popup_open_flag = True
            else:
                self.error_msg = "[HATA] Grafiği çizmek için önce 'COMPUTE ALL' yapmalısınız."

        imgui.same_line()

        # SPIKY BUTONU
        if imgui.button("Spiky", btn_size):
            self.active_operation = "Spiky"
            # Spike kısmının PCA/Silhouette adımı farklı çalıştığı veya olmadığı için
            # şimdilik popup çizdirmiyoruz, sadece operasyonu işaretliyoruz.

        imgui.end_child()

        # --- POP-UP TETİKLEYİCİSİ ---
        if self.popup_open_flag:
            imgui.open_popup(self.popup_title)
            self.popup_open_flag = False

        # --- ANA İÇERİK ALANI ---
        imgui.begin_child("KMeansMainContent", (width, height - 70), True)

        if self.master_df is not None:
            if self.error_msg:
                imgui.text_colored((1.0, 0.2, 0.2, 1.0), self.error_msg)
            else:
                imgui.text_colored((0.5, 1.0, 0.5, 1.0), "BÜTÜN ANALİZLER BAŞARIYLA TAMAMLANDI!")
                imgui.separator()
                imgui.spacing()

                # 4 SÜTUN AYARI
                imgui.columns(4, "MasterColumns", True)
                listbox_height = height - 160

                # 1. SÜTUN: DEAD
                imgui.text_colored((1.0, 0.4, 0.4, 1.0), "DEAD CHANNELS")
                dead_df = self.master_df[self.master_df['CATEGORY'] == 'Dead']
                imgui.begin_child("DeadBox", (-1, listbox_height), True)
                for _, row in dead_df.iterrows():
                    imgui.selectable(f"CH: {int(row['RCV_NO'])}", False)
                imgui.end_child()
                imgui.next_column()

                # 2. SÜTUN: WEAK
                imgui.text_colored((1.0, 0.6, 0.2, 1.0), "WEAK CHANNELS")
                weak_df = self.master_df[self.master_df['CATEGORY'] == 'Weak'].sort_values('WEAK_Z_TOTAL',
                                                                                           ascending=True)
                imgui.begin_child("WeakBox", (-1, listbox_height), True)
                for _, row in weak_df.iterrows():
                    imgui.selectable(f"CH: {int(row['RCV_NO'])}  |  Z: {row['WEAK_Z_TOTAL']:.2f}", False)
                imgui.end_child()
                imgui.next_column()

                # 3. SÜTUN: NOISY
                imgui.text_colored((1.0, 1.0, 0.4, 1.0), "NOISY CHANNELS")
                noisy_df = self.master_df[self.master_df['CATEGORY'] == 'Noisy'].sort_values('NOISY_Z_TOTAL',
                                                                                             ascending=False)
                imgui.begin_child("NoisyBox", (-1, listbox_height), True)
                for _, row in noisy_df.iterrows():
                    imgui.selectable(f"CH: {int(row['RCV_NO'])}  |  Z: {row['NOISY_Z_TOTAL']:.2f}", False)
                imgui.end_child()
                imgui.next_column()

                # 4. SÜTUN: SPIKY
                imgui.text_colored((0.8, 0.4, 0.8, 1.0), "SPIKY CHANNELS")
                spiky_df = self.master_df[self.master_df['CATEGORY'] == 'Spike'].sort_values('SPIKE_SCORE',
                                                                                             ascending=False)
                imgui.begin_child("SpikyBox", (-1, listbox_height), True)
                for _, row in spiky_df.iterrows():
                    score_val = row['SPIKE_SCORE']
                    if pd.notna(score_val):
                        imgui.selectable(f"CH: {int(row['RCV_NO'])}  |  Score: {score_val:.2f}", False)
                    else:
                        imgui.selectable(f"CH: {int(row['RCV_NO'])}", False)
                imgui.end_child()
                imgui.next_column()

                imgui.columns(1)

        else:
            imgui.text_disabled("Lütfen yukarıdaki menüden işlem seçin veya COMPUTE ALL ile tüm analizi başlatın.")
            if self.error_msg:
                imgui.text_colored((1.0, 0.2, 0.2, 1.0), self.error_msg)

        imgui.end_child()

        # --- DİNAMİK POP-UP (DIALOG BOX) ÇİZİMİ ---
        # Tıklanan butona göre doğru başlığı ve özellikleri belirler
        popups_to_check = [
            ("Bad Trace (Dead Channel) Analysis", "DEAD", "Dead"),
            ("Weak Channel Analysis", "WEAK", "Weak"),
            ("Noisy Channel Analysis", "NOISY", "Noisy")
        ]

        for p_title, p_prefix, target_cat in popups_to_check:
            opened, _ = imgui.begin_popup_modal(p_title, None, imgui.WindowFlags_.always_auto_resize)
            if opened:
                plot_height = 400
                scatter_width = 500
                bar_width = 400

                implot.push_style_color(implot.Col_.plot_bg, (1.0, 1.0, 1.0, 1.0))

                # PCA Grafiği
                if implot.begin_plot(f"{target_cat} Channels PCA", size=(scatter_width, plot_height)):
                    implot.setup_axes("Principal Component 1", "Principal Component 2")
                    # Eskiden sabit olan (-20, 20) limitlerini kaldırdık, çünkü Weak ve Noisy'de eksenler değişebilir (Auto-fit yapacak)

                    for k in range(self.optimal_k):
                        # İlgili kategorinin Cluster ve PCA verisini çek
                        kume_verisi = self.master_df[self.master_df[f'{p_prefix}_CLUSTER'] == k].copy()

                        # Önceden elenmiş kanallar nedeniyle oluşan NaN değerleri grafiği çökertmemesi için temizle
                        kume_verisi = kume_verisi.dropna(subset=[f'{p_prefix}_PCA1', f'{p_prefix}_PCA2'])

                        if not kume_verisi.empty:
                            x = kume_verisi[f'{p_prefix}_PCA1'].values
                            y = kume_verisi[f'{p_prefix}_PCA2'].values

                            has_target = (kume_verisi['CATEGORY'] == target_cat).any()
                            lbl = target_cat if has_target else "Normal"

                            implot.plot_scatter(f"Cluster {k} ({lbl}) ({len(kume_verisi)})", x, y)
                    implot.end_plot()

                imgui.same_line()

                # Silhouette Bar Grafiği
                if implot.begin_plot("Optimal k Selection", size=(bar_width, plot_height)):
                    implot.setup_axes("Number of Clusters (k)", "Silhouette Score")

                    if self.silhouette_scores:
                        ks = np.array(list(self.silhouette_scores.keys()), dtype=np.float64)
                        vals = np.array(list(self.silhouette_scores.values()), dtype=np.float64)

                        implot.setup_axes_limits(1, 9, 0, float(np.max(vals)) * 1.2, imgui.Cond_.always)
                        implot.plot_bars("Silhouette", ks, vals, 0.4)

                    implot.end_plot()

                implot.pop_style_color()

                imgui.spacing()
                imgui.separator()
                imgui.spacing()

                if imgui.button("Kapat", (120, 35)):
                    imgui.close_current_popup()

                imgui.end_popup()