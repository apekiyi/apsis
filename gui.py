import gc
from imgui_bundle import imgui, immapp, implot  # implot eklendi
from Window.viewer import SeismicViewer
from Import.import_view import ImportView
from MAP.rms_viewer import RMSViewer
from Trace.trace_viewer import TraceViewer
from Export.export import ExportViewer

# K-Means için yeni import
from KMeans.kmeans_viewer import KMeansViewer


class TraceNovaApp:
    def __init__(self):
        # ÇÖZÜM 1: Programın doğrudan Window yerine Import sekmesinde açılmasını sağlıyoruz.
        # Böylece henüz oluşturulmamış veya kilitli olabilecek amp.dat doğrudan okunmaya çalışmaz.
        self.active_tab = "Import"

        # Tüm viewer nesnelerini başlangıçta None yapıyoruz (Lazy Initialization)
        self.import_view = None
        self.viewer = None
        self.rms_viewer = None
        self.compute_view = None
        self.kmeans_viewer = None  # K-Means değişkeni
        self.trace_viewer = None
        self.shot_viewer = None
        self.export_view = None

    def ui(self):
        # Sadece ImportView her zaman hazır olmalıdır çünkü giriş kapımız burası
        if self.import_view is None:
            self.import_view = ImportView(self)

        # Ekran boyutlarını al
        io = imgui.get_io()
        w_size = io.display_size

        # --- SIDEBAR (Sol Menü) ---
        imgui.set_next_window_pos((0, 0))
        imgui.set_next_window_size((200, w_size.y))

        sidebar_flags = (imgui.WindowFlags_.no_title_bar |
                         imgui.WindowFlags_.no_resize |
                         imgui.WindowFlags_.no_move |
                         imgui.WindowFlags_.no_scrollbar)

        imgui.begin("Sidebar", flags=sidebar_flags)

        # Başlık Bölümü
        imgui.spacing()
        imgui.text_colored((0.4, 0.7, 1.0, 1.0), " APSIS")
        imgui.separator()
        imgui.spacing()

        # Menü Butonları (K-Means Compute'dan sonraya eklendi)
        tabs = ["Import", "Window", "RMS", "Compute","Trace Check", "Export"]
        btn_size = (185, 45)

        for tab in tabs:
            is_active = (self.active_tab == tab)
            if is_active:
                imgui.push_style_color(imgui.Col_.button, (0.15, 0.35, 0.55, 1.0))

            if imgui.button(tab, btn_size):
                self.active_tab = tab

                # ÇÖZÜM 3: Kullanıcı sekmeler arasında geçiş yaptığında, diğer pencerelerin açık
                # bırakmış olabileceği dosya referanslarını bellekten temizlemek için
                # Garbage Collector'ı tetikliyoruz.
                if tab == "Import":
                    gc.collect()

            if is_active:
                imgui.pop_style_color()
            imgui.spacing()

        imgui.end()

        # --- MAIN VIEWPORT (Sağ Çizim Alanı) ---
        imgui.set_next_window_pos((200, 0))
        imgui.set_next_window_size((w_size.x - 200, w_size.y))

        viewport_flags = (imgui.WindowFlags_.no_title_bar |
                          imgui.WindowFlags_.no_resize |
                          imgui.WindowFlags_.no_move)

        imgui.begin("MainViewport", flags=viewport_flags)

        # İçerik Yönlendirmesi ve Dinamik Başlatma (Lazy Loading)
        if self.active_tab == "Import":
            self.import_view.draw_import_content(w_size.x - 200, w_size.y)

        elif self.active_tab == "Window":
            if self.viewer is None:
                self.viewer = SeismicViewer()
            self.viewer.draw_window_content(200, 0, w_size.x - 200, w_size.y)

        elif self.active_tab == "RMS":
            if self.rms_viewer is None:
                self.rms_viewer = RMSViewer(self)
            self.rms_viewer.draw_rms_content(w_size.x - 200, w_size.y)

        # K-Means Yönlendirmesi
        elif self.active_tab == "Compute":
            if self.kmeans_viewer is None:
                self.kmeans_viewer = KMeansViewer(self)
            self.kmeans_viewer.draw_kmeans_content(w_size.x - 200, w_size.y)

        elif self.active_tab == "Trace Check":
            if self.trace_viewer is None:
                self.trace_viewer = TraceViewer()
            self.trace_viewer.draw_window_content(200, 0, w_size.x - 200, w_size.y)

        elif self.active_tab == "Export":
            if self.export_view is None:
                self.export_view = ExportViewer()
            self.export_view.draw_compute_content(w_size.x - 200, w_size.y)

        else:
            imgui.text(f"DASHBOARD > {self.active_tab.upper()}")
            imgui.separator()
            imgui.text_disabled("\nThis section is under development.")

        imgui.end()


def main():
    app = TraceNovaApp()
    params = immapp.RunnerParams()
    params.app_window_params.window_title = "APSIS"
    params.app_window_params.restore_previous_geometry = True

    params.callbacks.show_gui = app.ui

    # --- IMPLOT ÇÖZÜMÜ ---
    # ImGui arayüzü ayağa kalkar kalkmaz ImPlot'un altyapısını başlatıyoruz
    params.callbacks.post_init = lambda: implot.create_context()
    # Program kapatılırken ImPlot'u bellekten güvenlice siliyoruz
    params.callbacks.before_exit = lambda: implot.destroy_context()
    # ---------------------

    immapp.run(params)


if __name__ == "__main__":
    main()