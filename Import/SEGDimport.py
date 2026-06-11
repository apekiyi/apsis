import os
import glob
import numpy as np
from Import.SegdReader import SegdReader
from Import.Filter import SeismicFilter


def run_import_process(source_dir, output_dir, low_cut, high_cut, order):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    reader = SegdReader()

    # Tüm dosyaları al, klasörleri ele
    all_entries = glob.glob(os.path.join(source_dir, "*"))
    files = [f for f in all_entries if os.path.isfile(f)]

    if not files:
        print(f"Hata: Klasörde dosya bulunamadı.")
        return

    files.sort(key=os.path.getctime)

    amp_path = os.path.join(output_dir, "amp.dat")
    sp_path = os.path.join(output_dir, "sp_no.dat")
    info_path = os.path.join(output_dir, "info.dat")

    total_traces = 0
    samples_per_trace = 0
    sample_interval = 0

    with open(amp_path, "wb") as amp_file, open(sp_path, "w") as sp_file:
        for file_path in files:
            file_name = os.path.basename(file_path)
            try:
                data = reader.read_segd(file_path)
                ntr, ns = data.shape

                fs = SeismicFilter.get_fs(reader.sample_int)
                nyquist = (1 / (2 * reader.sample_int)) * 1000
                actual_high_cut = high_cut if high_cut < nyquist else nyquist - 1

                data_filter = SeismicFilter.bandpass(data, low_cut, actual_high_cut, fs, order)
            #    data_filter=data

                if samples_per_trace == 0:
                    samples_per_trace = ns
                    sample_interval = reader.sample_int

                data_filter.astype(np.float32).tofile(amp_file)
                sp_file.write(f"{reader.file_number} {reader.sp_number} {reader.water_depth:.2f}\n")

                total_traces += ntr
                print(f"Processed: {file_name}")

            except Exception as e:
                # SEGD olmayan dosyaları sessizce atlar veya hata basar
                print(f"Skipped/Error ({file_name}): {str(e)}")

    with open(info_path, "w") as info_file:
        info_file.write(f"Total_Traces_Sum: {total_traces}\n")
        info_file.write(f"Samples_Per_Trace: {samples_per_trace}\n")
        info_file.write(f"Sample_Interval: {sample_interval}\n")
        info_file.write(f"Total_Files_Processed: {len(files)}\n")