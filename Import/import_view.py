import threading
import tkinter as tk
from tkinter import filedialog
from imgui_bundle import imgui
from pathlib import Path
import gc
import os
from Import.SEGDimport import run_import_process
from Import.geometry import run_geometry_generation


class ImportView:
    def __init__(self, parent):
        self.p = parent
        self.source_dir = ""

        # Geometri Parametreleri
        self.num_receivers = "636"
        self.near_offset = "200.0"
        self.chan_interval = "12.5"
        self.near_chan = "636"  # Varsayılan olarak 636 (1. kanal en uzak mantığı için)

        # Filtre Parametreleri
        self.low_cut = "4.0"
        self.high_cut = "250.0"
        self.order = "4"

        self.is_importing = False
        self.import_progress = 0.0
        self.import_status_msg = ""

    def _open_folder_dialog(self):
        root = tk.Tk()
        root.withdraw()
        path = filedialog.askdirectory()
        if path:
            self.source_dir = path
        root.destroy()

    def draw_import_content(self, width, height):
        imgui.begin_child("ImportContentChild", imgui.ImVec2(width, height), True)

        imgui.text_colored((0.4, 0.7, 1.0, 1.0), "SEISMIC DATA & GEOMETRY SETTINGS")
        imgui.separator()
        imgui.spacing()

        imgui.text("Source Folder:")
        imgui.set_next_item_width(width * 0.6)
        _, self.source_dir = imgui.input_text("##src", self.source_dir)
        imgui.same_line()
        if imgui.button("Browse"):
            self._open_folder_dialog()

        imgui.spacing()
        imgui.separator()
        imgui.text_colored((0.9, 0.6, 0.2, 1.0), "GEOMETRY DEFINITION (Manual Entry)")

        imgui.push_item_width(150)
        _, self.num_receivers = imgui.input_text("Number of Receivers", self.num_receivers)
        _, self.near_offset = imgui.input_text("Near Offset (m)", self.near_offset)
        _, self.chan_interval = imgui.input_text("Channel Interval (m)", self.chan_interval)
        _, self.near_chan = imgui.input_text("Near Channel No", self.near_chan)  # Yeni Eklenen Girdi
        imgui.pop_item_width()

        imgui.spacing()
        imgui.separator()

        imgui.text("Filter Settings:")
        imgui.push_item_width(150)
        _, self.low_cut = imgui.input_text("Low Cut (Hz)", self.low_cut)
        _, self.high_cut = imgui.input_text("High Cut (Hz)", self.high_cut)
        _, self.order = imgui.input_text("Filter Order", self.order)
        imgui.pop_item_width()

        imgui.spacing()
        imgui.spacing()

        btn_disabled = self.is_importing
        if btn_disabled:
            imgui.begin_disabled()

        if imgui.button("RUN PROCESS", imgui.ImVec2(250, 60)):
            if self.source_dir:
                self._start_async_import()
            else:
                self.import_status_msg = "Please select a source folder first."

        if btn_disabled:
            imgui.end_disabled()

        imgui.end_child()
        self._draw_progress_modal()

    def _start_async_import(self):
        self.is_importing = True
        self.import_progress = 0.0
        self.import_status_msg = "Initializing..."

        output_path = Path(__file__).resolve().parent.parent / "OUTPUT"
        output_path.mkdir(parents=True, exist_ok=True)

        def worker():
            try:
                gc.collect()

                for filename in ["amp.dat", "hdr.dat"]:
                    target_file = output_path / filename
                    if target_file.exists():
                        try:
                            os.remove(target_file)
                        except OSError:
                            pass

                # Sayısal dönüşümler
                l_cut = float(self.low_cut)
                h_cut = float(self.high_cut)
                f_order = int(self.order)

                n_receivers = int(self.num_receivers)
                n_offset = float(self.near_offset)
                c_interval = float(self.chan_interval)
                n_chan = int(self.near_chan)  # İnteger'a dönüştürülüyor

                # Step 1: Filtreleme işlemi
                self.import_status_msg = "Step 1: Filtering seismic data..."
                self.import_progress = 0.3
                run_import_process(self.source_dir, str(output_path), l_cut, h_cut, f_order)

                # Step 2: Geometri üretimi (n_chan parametresi eklendi)
                self.import_status_msg = "Step 2: Generating geometry headers..."
                self.import_progress = 0.7
                run_geometry_generation(str(output_path), n_receivers, n_offset, c_interval, n_chan)

                self.import_progress = 1.0
                self.import_status_msg = "Success! Data & Geometry ready."
            except Exception as e:
                self.import_status_msg = f"Error: {str(e)}"
                self.import_progress = 0.0
                self.is_importing = False
            finally:
                if "Success" in self.import_status_msg:
                    self.is_importing = False

        threading.Thread(target=worker, daemon=True).start()

    def _draw_progress_modal(self):
        show_modal = self.is_importing or (
                    self.import_progress == 1.0 and self.import_status_msg != "") or "Error" in self.import_status_msg

        if show_modal:
            imgui.open_popup("Process Status")

        if imgui.begin_popup_modal("Process Status", None, imgui.WindowFlags_.always_auto_resize)[0]:
            imgui.text(self.import_status_msg)
            imgui.spacing()
            imgui.progress_bar(self.import_progress, imgui.ImVec2(350, 28))

            if not self.is_importing:
                imgui.spacing()
                if imgui.button("OK", imgui.ImVec2(350, 35)):
                    self.import_status_msg = ""
                    self.import_progress = 0.0
                    imgui.close_current_popup()
            imgui.end_popup()