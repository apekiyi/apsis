import os
import pandas as pd
import numpy as np
from imgui_bundle import imgui
from pathlib import Path


class ExportViewer:
    def __init__(self):
        self.output_dir = str(Path(__file__).resolve().parent.parent / "OUTPUT")

        self.stats = {
            "Number of samples": 0,
            "Sample Interval": 0.0,
            "Number of Total Channel": 0,
            "First SP": 0,
            "Last SP": 0,
            "First FFID": 0,
            "Last FFID": 0,
            "Min Depth": 0.0,
            "Max Depth": 0.0,
        }

        self.channel_keys = ["Dead", "Weak", "Noisy", "Spike"]
        self.sp_keys = ["SP_Above", "SP_Deep"]
        self.all_keys = self.channel_keys + self.sp_keys

        self.data_lists = {key: [] for key in self.all_keys}
        self.selected_states = {key: {} for key in self.all_keys}

        self.export_filename = "TraceNova_Report.xlsx"
        self.message = ""

        self.load_metadata()
        self.load_analysis_results()

    def load_metadata(self):
        info_path = os.path.join(self.output_dir, "info.dat")

        if os.path.exists(info_path):
            try:
                with open(info_path, "r", encoding="utf8", errors="ignore") as f:
                    for line in f:
                        if "Samples_Per_Trace:" in line:
                            self.stats["Number of samples"] = int(line.split(":")[1].strip())
                        elif "Sample_Interval:" in line:
                            self.stats["Sample Interval"] = float(line.split(":")[1].strip())
                        elif "Total_Traces_Sum:" in line:
                            self.stats["Number of Total Channel"] = int(line.split(":")[1].strip())
                        elif "Total_Files_Processed:" in line:
                            self.stats["Number of Files (SEG-D)"] = int(line.split(":")[1].strip())
            except Exception as e:
                print(f"info.dat read error: {e}")

        sp_path = os.path.join(self.output_dir, "SP_NO.DAT")

        if os.path.exists(sp_path):
            try:
                sp_data = np.loadtxt(sp_path)

                if sp_data.ndim == 1:
                    sp_data = sp_data.reshape(1, -1)

                if sp_data.size > 0 and sp_data.shape[1] >= 2:
                    self.stats["First FFID"] = int(sp_data[0, 0])
                    self.stats["Last FFID"] = int(sp_data[-1, 0])
                    self.stats["First SP"] = int(sp_data[0, 1])
                    self.stats["Last SP"] = int(sp_data[-1, 1])
            except Exception as e:
                print(f"SP_NO.DAT read error: {e}")

        hdr_path = os.path.join(self.output_dir, "hdr.dat")

        if os.path.exists(hdr_path):
            try:
                df_hdr = pd.read_csv(hdr_path, sep=r"\s+")
                if "RCV_DEPTH" in df_hdr.columns:
                    self.stats["Min Depth"] = float(df_hdr["RCV_DEPTH"].min())
                    self.stats["Max Depth"] = float(df_hdr["RCV_DEPTH"].max())
            except Exception as e:
                print(f"hdr.dat read error: {e}")

    def load_analysis_results(self):
        files = {
            "Dead": "dead.dat",
            "Weak": "weak.dat",
            "Noisy": "noisy.dat",
            "Spike": "spike.dat",
            "SP_Above": "sp_above.dat",
            "SP_Deep": "sp_deep.dat",
        }

        for key, fname in files.items():
            path = os.path.join(self.output_dir, fname)

            self.data_lists[key] = []
            self.selected_states[key] = {}

            if not os.path.exists(path):
                print(f"File not found: {path}")
                continue

            try:
                with open(path, "r", encoding="utf8", errors="ignore") as f:
                    for line in f:
                        parts = line.strip().split()
                        if not parts:
                            continue

                        try:
                            value = int(float(parts[0]))
                        except ValueError:
                            continue

                        if value not in self.selected_states[key]:
                            self.data_lists[key].append(value)
                            self.selected_states[key][value] = True

                self.data_lists[key].sort()

            except Exception as e:
                print(f"{fname} read error: {e}")

    def draw_compute_content(self, panel_w, panel_h):
        imgui.text_colored((0.4, 0.7, 1.0, 1.0), "EXPORT TO EXCEL (.xlsx)")
        imgui.separator()

        if imgui.button("Reload Lists", imgui.ImVec2(130, 0)):
            self.load_metadata()
            self.load_analysis_results()
            self.message = "Lists reloaded."

        imgui.spacing()
        imgui.separator()
        imgui.spacing()

        list_height = max(280, int(panel_h * 0.52))
        gap = 8.0
        available_w = imgui.get_content_region_avail().x
        col_w = max(120.0, (available_w - gap * (len(self.all_keys) - 1)) / len(self.all_keys))

        for i, title in enumerate(self.all_keys):
            if i > 0:
                imgui.same_line(0, gap)

            prefix = "SP" if title in self.sp_keys else "CH"

            imgui.begin_group()

            imgui.text_colored((1.0, 0.8, 0.2, 1.0), title)
            imgui.separator()

            imgui.begin_child(
                f"Child_{title}",
                imgui.ImVec2(col_w, list_height),
                True
            )

            if not self.data_lists[title]:
                imgui.text_colored((0.8, 0.3, 0.3, 1.0), "No data")
            else:
                for value in self.data_lists[title]:
                    _, self.selected_states[title][value] = imgui.checkbox(
                        f"{prefix} {value}##{title}_{value}",
                        self.selected_states[title][value]
                    )

            imgui.end_child()

            selected_count = sum(
                1 for _, selected in self.selected_states[title].items() if selected
            )

            imgui.text(f"Selected: {selected_count}/{len(self.data_lists[title])}")

            imgui.end_group()

        imgui.spacing()
        imgui.separator()
        imgui.spacing()

        imgui.set_next_item_width(400)
        _, self.export_filename = imgui.input_text("File Name", self.export_filename)

        imgui.same_line()

        if imgui.button("SAVE EXCEL", imgui.ImVec2(150, 0)):
            self.execute_excel_export()

        if self.message:
            imgui.spacing()
            imgui.text_wrapped(self.message)

    def execute_excel_export(self):
        try:
            export_data = {}

            for key in self.all_keys:
                export_data[key] = [
                    value
                    for value, selected in self.selected_states[key].items()
                    if selected
                ]

            df_export = pd.DataFrame.from_dict(export_data, orient="index").transpose()

            full_path = os.path.join(self.output_dir, self.export_filename)

            with pd.ExcelWriter(full_path, engine="openpyxl") as writer:
                sheet_name = "Seismic_Report"

                df_export.to_excel(
                    writer,
                    index=False,
                    startrow=9,
                    sheet_name=sheet_name
                )

                sheet = writer.sheets[sheet_name]

                for i, (key, value) in enumerate(self.stats.items()):
                    sheet.cell(row=i + 1, column=1).value = key
                    sheet.cell(row=i + 1, column=2).value = value

                from openpyxl.styles import Font, Alignment
                from openpyxl.utils import get_column_letter

                for cell in sheet[10]:
                    cell.font = Font(bold=True)
                    cell.alignment = Alignment(horizontal="center")

                for row in range(1, len(self.stats) + 1):
                    sheet.cell(row=row, column=1).font = Font(bold=True)

                for col in range(1, sheet.max_column + 1):
                    col_letter = get_column_letter(col)
                    max_len = 0

                    for cell in sheet[col_letter]:
                        if cell.value is not None:
                            max_len = max(max_len, len(str(cell.value)))

                    sheet.column_dimensions[col_letter].width = max(
                        12,
                        min(max_len + 2, 25)
                    )

            self.message = f"Success: Excel saved to {full_path}"

        except Exception as e:
            self.message = f"Error: {str(e)}"