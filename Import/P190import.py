import os
import math
import numpy as np
from scipy.spatial import KDTree


def read_sp_mapping(sp_no_path):
    """
    sp_no.dat dosyasından FFID ve SP eşleşmesini okur.
    Dosya yapısı: [FILE_NO SP_NO]
    Dönen: {SP_NO: FILE_NO} sözlüğü
    """
    try:
        data = np.loadtxt(sp_no_path)
        if data.ndim == 1:
            # Tek satır varsa
            return {int(data[1]): int(data[0])}
        else:
            # Çoklu satır varsa sözlük oluştur: {SP: FFID}
            return {int(row[1]): int(row[0]) for row in data}
    except Exception as e:
        raise RuntimeError(f"sp_no.dat okuma hatası: {e}")


def round_to_seismic_standard(value):
    standards = [3.125, 6.25, 12.5, 25.0, 50.0]
    return min(standards, key=lambda x: abs(x - value))


def run_p190_process(p190_path, output_dir):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    sp_no_path = os.path.join(output_dir, "sp_no.dat")
    out_file = os.path.join(output_dir, "hdr.dat")

    # SP -> FILE_NO eşleşmesini al
    sp_to_file_map = read_sp_mapping(sp_no_path)
    allowed_sp_set = set(sp_to_file_map.keys())

    s_records = []  # [SP_NO, SP_X, SP_Y, SP_DEPTH]
    r_records = []  # [SP_NO, RCV_NO, R_X, R_Y, OFFSET, CDP_X, CDP_Y]

    curr_sx, curr_sy, curr_sp, curr_sd = 0.0, 0.0, None, 0.0
    current_sp_allowed = False

    with open(p190_path, 'r') as f:
        for line in f:
            if line.startswith('S') and len(line) >= 70:
                try:
                    sp_str = line[20:25].strip().replace(" ", "")
                    curr_sp = int(float(sp_str))
                    current_sp_allowed = curr_sp in allowed_sp_set
                    if current_sp_allowed:
                        curr_sx = float(line[46:55].strip())
                        curr_sy = float(line[55:64].strip())
                        curr_sd = float(line[64:70].strip())
                        s_records.append([curr_sp, curr_sx, curr_sy, curr_sd])
                except:
                    current_sp_allowed = False
                    continue

            elif line.startswith('R') and len(line) >= 20:
                if not current_sp_allowed:
                    continue
                segments = [line[1:26], line[27:52], line[53:79]]
                for seg in segments:
                    if len(seg) < 20: continue
                    try:
                        r_no = int(float(seg[0:4].strip()))
                        rx = float(seg[4:13].strip())
                        ry = float(seg[13:22].strip())
                        cdp_x = (curr_sx + rx) / 2.0
                        cdp_y = (curr_sy + ry) / 2.0
                        offset = math.sqrt((curr_sx - rx) ** 2 + (curr_sy - ry) ** 2)
                        r_records.append([curr_sp, r_no, rx, ry, offset, cdp_x, cdp_y])
                    except:
                        continue

    if not s_records or not r_records:
        print("Hata: P190 eşleşmesi yapılamadı.")
        return

    s_data = np.array(s_records)
    r_data = np.array(r_records)

    # 1. Aralık Hesaplama ve CDP Numaralandırma
    sp_dist = np.sqrt(np.diff(s_data[:, 1]) ** 2 + np.diff(s_data[:, 2]) ** 2)
    avg_sp_interval = round_to_seismic_standard(np.median(sp_dist))

    first_sp_receivers = r_data[r_data[:, 0] == s_data[0, 0]]
    rcv_dist = np.sqrt(np.diff(first_sp_receivers[:, 2]) ** 2 + np.diff(first_sp_receivers[:, 3]) ** 2)
    avg_rcv_interval = round_to_seismic_standard(np.median(rcv_dist))

    cdp_interval = avg_rcv_interval / 2.0
    source_pos = r_data[:, 0] * avg_sp_interval
    receiver_pos = source_pos - (r_data[:, 1] * avg_rcv_interval)
    midpoint = (source_pos + receiver_pos) / 2.0
    cdp_nos = np.round(midpoint / cdp_interval).astype(int) + 1000

    # 2. RCV_DEPTH İnterpolasyonu
    tree = KDTree(s_data[:, 1:3])
    distances, indices = tree.query(r_data[:, 5:7], k=2)
    eps = 1e-10
    weights = 1.0 / (distances + eps)
    neighbor_depths = s_data[indices, 3]
    rcv_depths = np.sum(weights * neighbor_depths, axis=1) / np.sum(weights, axis=1)

    # 3. Final Tablo Oluşturma
    output_rows = []
    # SP koordinatlarını hızlı erişim için haritala
    sp_coords_map = {int(s[0]): (s[1], s[2], s[3]) for s in s_data}

    for i in range(len(r_data)):
        sp_id = int(r_data[i, 0])
        file_no = sp_to_file_map.get(sp_id, 0)
        sx, sy, sd = sp_coords_map[sp_id]

        row = [
            sp_id,  # 1. SP_NO
            file_no,  # 2. FILE_NO
            int(r_data[i, 1]),  # 3. RCV_NO
            cdp_nos[i],  # 4. CDP_NO
            sx,  # SP_X
            sy,  # SP_Y
            r_data[i, 2],  # RCV_X
            r_data[i, 3],  # RCV_Y
            r_data[i, 5],  # CDP_X
            r_data[i, 6],  # CDP_Y
            sd,  # SP_DEPTH
            rcv_depths[i],  # RCV_DEPTH
            r_data[i, 4]  # OFFSET
        ]
        output_rows.append(row)

    # Header ve Kayıt
    header = "SP_NO FILE_NO RCV_NO CDP_NO SP_X SP_Y RCV_X RCV_Y CDP_X CDP_Y SP_DEPTH RCV_DEPTH OFFSET"
    # Format: İlk 4 sütun tam sayı (%d), geri kalanı 4 basamaklı float (%.4f)
    fmt = '%d %d %d %d %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f'

    np.savetxt(out_file, output_rows, fmt=fmt, header=header, comments='')
    print(f"hdr.dat başarıyla güncellendi. Toplam kayıt: {len(output_rows)}")