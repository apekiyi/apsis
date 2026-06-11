import numpy as np
import json
import os


# --- İÇ İÇE GEÇMİŞ SİSMİK DALGACIK (NESTED WAVELET) ÜRETECİ ---
def generate_nested_wavelet(f_dom, dt, length):
    t = np.arange(-length / 2, (length - dt) / 2, dt)
    w_base = (1.0 - 2.0 * (np.pi ** 2) * (f_dom ** 2) * (t ** 2)) * np.exp(-(np.pi ** 2) * (f_dom ** 2) * (t ** 2))

    composite = np.zeros_like(w_base)
    composite += w_base

    shift1 = int(0.012 / dt)
    composite[shift1:] += w_base[:-shift1] * 0.7

    shift2 = int(0.024 / dt)
    composite[shift2:] += w_base[:-shift2] * -0.5

    shift3 = int(0.036 / dt)
    composite[shift3:] += w_base[:-shift3] * 0.3

    max_val = np.max(np.abs(composite))
    composite = (composite / max_val) * 100.0

    return composite


def generate_apsis_compatible_synthetic_data():
    output_dir = "OUTPUT"
    os.makedirs(output_dir, exist_ok=True)
    print(f"'{output_dir}' klasörü hazırlandı. Veriler üretiliyor...")

    # --- 1. PARAMETRELER ---
    num_shots = 500
    num_channels = 500
    sample_rate = 2.0
    num_samples = 3500
    dt_sec = sample_rate / 1000.0
    total_traces = num_shots * num_channels

    start_file_no = 1716
    start_sp_no = 27267
    near_offset = 200.0
    rec_interval = 12.5
    water_velocity = 1500.0

    wavelet_length = 0.4
    wavelet = generate_nested_wavelet(f_dom=30.0, dt=dt_sec, length=wavelet_length)
    half_wavelet_len = len(wavelet) // 2

    # --- GERÇEKÇİ JEOLOJİK BATİMETRİ ---
    x = np.linspace(0, 1, num_shots)
    depth_profile = 1200.0 + (600.0 * x) + (150.0 * np.sin(4 * np.pi * x)) + (50.0 * np.cos(7 * np.pi * x))
    depth_profile += np.random.normal(loc=0.0, scale=2.0, size=num_shots)

    # --- 2. INFO.DAT DOSYASI ---
    with open(os.path.join(output_dir, 'info.dat'), 'w') as f:
        f.write(f"Total_Traces_Sum: {total_traces}\n")
        f.write(f"Samples_Per_Trace: {num_samples}\n")
        f.write(f"Sample_Interval: {sample_rate}\n")
        f.write(f"Total_Files_Processed: {num_shots}\n")

    # --- 3. SP_NO.DAT, HDR.DAT VE AMP.DAT HAZIRLIĞI ---
    sp_data = np.zeros((num_shots, 3), dtype=np.float64)
    hdr = np.zeros((total_traces, 5), dtype=np.float64)

    # NORMAL KANAL ARKA PLAN GÜRÜLTÜSÜ (1.0)
    data = np.random.normal(loc=0.0, scale=1.0, size=(num_shots, num_channels, num_samples))

    idx = 0
    for s_idx in range(num_shots):
        file_no = start_file_no + s_idx
        sp_no = start_sp_no + s_idx

        current_depth = depth_profile[s_idx]
        sp_data[s_idx] = [file_no, sp_no, current_depth]
        t0 = (2.0 * current_depth) / water_velocity

        for r_idx in range(num_channels):
            rcv_no = r_idx + 1
            offset = near_offset + (r_idx * rec_interval)

            hdr[idx] = [file_no, sp_no, rcv_no, offset, current_depth]
            idx += 1

            # 1. BİRİNCİL YANSIMA
            tx_primary = np.sqrt(t0 ** 2 + (offset / water_velocity) ** 2)
            tx_sample_p = int(tx_primary / dt_sec)

            start_idx_p = tx_sample_p - half_wavelet_len
            end_idx_p = tx_sample_p + half_wavelet_len + (1 if len(wavelet) % 2 != 0 else 0)

            if start_idx_p >= 0 and end_idx_p < num_samples:
                data[s_idx, r_idx, start_idx_p:end_idx_p] += wavelet

            # 2. TEKRARLI YANSIMA (MULTIPLE)
            tx_multiple = np.sqrt((2.0 * t0) ** 2 + (offset / water_velocity) ** 2)
            tx_sample_m = int(tx_multiple / dt_sec)

            start_idx_m = tx_sample_m - half_wavelet_len
            end_idx_m = tx_sample_m + half_wavelet_len + (1 if len(wavelet) % 2 != 0 else 0)

            if start_idx_m >= 0 and end_idx_m < num_samples:
                data[s_idx, r_idx, start_idx_m:end_idx_m] += wavelet * (-0.4)

    np.savetxt(os.path.join(output_dir, 'sp_no.dat'), sp_data, fmt='%d %d %.2f', delimiter=' ')
    header_str = "FILE_NO SP_NO RCV_NO OFFSET RCV_DEPTH"
    np.savetxt(os.path.join(output_dir, 'hdr.dat'), hdr, fmt='%d %d %d %.2f %.2f', delimiter=' ', header=header_str,
               comments='')

    # Mevcut sabiti sil ve şunları ekle:
    vw_count = np.random.randint(1, 11)
    w_count = np.random.randint(1, 11)
    n_count = np.random.randint(1, 11)
    vn_count = np.random.randint(1, 11)
    sp_count = np.random.randint(1, 11)

    total_anomalies = vw_count + w_count + n_count + vn_count + sp_count
    anomalous_indices = np.random.choice(num_channels, total_anomalies, replace=False)

    # İndeksleri dinamik dağıt
    cursor = 0
    vw_ch = anomalous_indices[cursor:cursor + vw_count]
    cursor += vw_count
    w_ch = anomalous_indices[cursor:cursor + w_count]
    cursor += w_count
    n_ch = anomalous_indices[cursor:cursor + n_count]
    cursor += n_count
    vn_ch = anomalous_indices[cursor:cursor + vn_count]
    cursor += vn_count
    sp_ch = anomalous_indices[cursor:cursor + sp_count]

    # --- 5. ANOMALİLERİN VERİYE İŞLENMESİ ---

    # 1. Very Weak (Dead Programı Yakalayacak): Sinyal tamamen silindi, düz çizgi (Max +/- 0.1)
    data[:, vw_ch, :] = np.random.normal(loc=0.0, scale=0.1, size=(num_shots, len(vw_ch), num_samples))

    # 2. Weak: Normal kanallardan daha fazla ayırmak için genlik %15'e çekildi (Eskiden %30'du)
    data[:, w_ch, :] *= 0.15

    # 3. Noisy: Normale çok yakın! Sadece 3.5'lik ince bir gürültü eklendi.
    data[:, n_ch, :] += np.random.normal(loc=0.0, scale=3.5, size=(num_shots, len(n_ch), num_samples))

    # 4. Very Noisy (Dead Programı Yakalayacak): Weak'in zıt kardeşi. Ana sinyali ezen 40.0 şiddetinde kaos.
    data[:, vn_ch, :] += np.random.normal(loc=0.0, scale=40.0, size=(num_shots, len(vn_ch), num_samples))

    # 5. Spike (Ayrı Sınıf): 300 ile 500 arasında patlayan sıçramalar
    for ch in sp_ch:
        for s in range(num_shots):
            if np.random.rand() < 0.20:
                spike_time_idx = np.random.randint(0, num_samples)
                data[s, ch, spike_time_idx] = np.random.choice([-1, 1]) * np.random.uniform(300.0, 500.0)

    data.astype(np.float32).tofile(os.path.join(output_dir, 'amp.dat'))

    # --- 6. GROUND TRUTH (DOĞRU TABLOSU) ---
    ground_truth = {
        "very_weak_channels_no": sorted([int(x) + 1 for x in vw_ch]),
        "weak_channels_no": sorted([int(x) + 1 for x in w_ch]),
        "noise_channels_no": sorted([int(x) + 1 for x in n_ch]),
        "very_noise_channels_no": sorted([int(x) + 1 for x in vn_ch]),  # Geri eklendi
        "spike_channels_no": sorted([int(x) + 1 for x in sp_ch])
    }

    with open(os.path.join(output_dir, 'ground_truth.json'), 'w') as f:
        json.dump(ground_truth, f, indent=4)

    print("İşlem tamam! Dead (Very Weak & Very Noisy), Weak, Noisy ve Spiky verileri oluşturuldu.")


if __name__ == "__main__":
    generate_apsis_compatible_synthetic_data()