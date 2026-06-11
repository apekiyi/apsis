import os
import numpy as np


def read_sp_mapping(sp_no_path):
    """3 sütunlu sp_no.dat dosyasını okur: FILE_NO, SP_NO, WATER_DEPTH"""
    try:
        data = np.loadtxt(sp_no_path)
        if data.ndim == 1:
            return [data]  # [FILE, SP, DEPTH]
        else:
            return data  # Her satır: [FILE, SP, DEPTH]
    except Exception as e:
        raise RuntimeError(f"sp_no.dat okuma hatası: {e}")


def run_geometry_generation(output_dir, num_receivers, near_offset, chan_interval, near_chan):
    """
    Kullanıcının seçtiği Near Channel No parametresine göre esnek geometri üretir.
    5 sütunlu hdr.dat oluşturur: FILE_NO, SP_NO, RCV_NO, OFFSET, DEPTH
    """
    sp_no_path = os.path.join(output_dir, "sp_no.dat")
    out_file = os.path.join(output_dir, "hdr.dat")

    # FILE_NO, SP_NO ve WATER_DEPTH bilgisini içeren listeyi al
    sp_mappings = read_sp_mapping(sp_no_path)

    # Kanallar her zaman 1'den num_receivers'a kadar artarak basılır
    channels = np.arange(1, num_receivers + 1)

    output_rows = []

    for mapping in sp_mappings:
        file_no = int(mapping[0])
        sp_id = int(mapping[1])
        depth = float(mapping[2])

        for r_no in channels:
            # Esnek Formül:
            # r_no kanalının atışa en yakın kanal olan 'near_chan' değerine olan kanal mesafesini buluyoruz.
            # Örn 1 (near_chan=1):   r_no=1 için abs(1-1)=0 -> near_offset + 0*interval (En yakın)
            #                       r_no=636 için abs(636-1)=635 -> near_offset + 635*interval (En uzak)
            # Örn 2 (near_chan=636): r_no=1 için abs(1-636)=635 -> near_offset + 635*interval (En uzak)
            #                       r_no=636 için abs(636-636)=0 -> near_offset + 0*interval (En yakın)
            channel_distance = abs(r_no - near_chan)
            current_offset = near_offset + (channel_distance * chan_interval)

            output_rows.append([file_no, sp_id, int(r_no), current_offset, depth])

    header = "FILE_NO SP_NO RCV_NO OFFSET RCV_DEPTH"
    fmt = '%d %d %d %.2f %.2f'
    np.savetxt(out_file, output_rows, fmt=fmt, header=header, comments='')