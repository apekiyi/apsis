import pandas as pd
import numpy as np
import warnings

warnings.filterwarnings("ignore")


# --- 5x5 KAYAN PENCERE ALGORİTMASI (Orijinal spike.py Matematiği) ---
def apply_sliding_window(df, value_col):
    # Veriyi 2B matrise çevir (Satırlar: RCV_NO, Sütunlar: FILE_NO)
    pivot_df = df.pivot(index='RCV_NO', columns='FILE_NO', values=value_col)

    rcv_indices = pivot_df.index.values
    file_indices = pivot_df.columns.values

    # NaN değerleri 0 ile doldur
    mat = pivot_df.fillna(0).values
    rows, cols = mat.shape
    score_mat = np.zeros_like(mat, dtype=float)

    for i in range(rows):
        for j in range(cols):
            target = mat[i, j]

            if target == 0:
                score_mat[i, j] = 0
                continue

            # 5x5 Pencere Sınırlarını Belirle (2 Sol-Sağ, 2 Alt-Üst)
            r_min, r_max = max(0, i - 2), min(rows, i + 3)
            c_min, c_max = max(0, j - 2), min(cols, j + 3)

            window = mat[r_min:r_max, c_min:c_max].copy()

            # Kendi satırındaki verileri hariç tut
            local_i = i - r_min
            window[local_i, :] = 0

            max_val = np.max(window)

            if max_val > 0:
                a = target / max_val
            else:
                a = target

            if a < 1:
                a = 0

            score_mat[i, j] = a

    # Matrisi DataFrame'e çevir ve "Erit" (Melt)
    score_df = pd.DataFrame(score_mat, index=rcv_indices, columns=file_indices)
    score_df.index.name = 'RCV_NO'
    score_df.columns.name = 'FILE_NO'

    melted_df = score_df.reset_index().melt(id_vars='RCV_NO', var_name='FILE_NO', value_name=f'{value_col}_score')

    return melted_df


def analyze_spiky_channels(rms, master_df, threshold=0.25):
    print(f"\n[4] Sivri Uçlu (Spiky) Kanallar Aranıyor (5x5 Pencere Algoritması ile)...")

    # 1. Sadece 'Normal' kategorisinde kalan (önceki testlerden geçen) kanalları filtrele
    aktif_kanallar = master_df[master_df['CATEGORY'] == 'Normal']['RCV_NO'].tolist()
    clean_rms_df = rms[rms['RCV_NO'].isin(aktif_kanallar)].copy()

    if clean_rms_df.empty:
        print("    İncelenecek 'Normal' kanal kalmadı.")
        return master_df

    # Sütun kontrolü yap (Eğer eksik sütun varsa uyar)
    beklenen_sutunlar = ['RMS_DEEP', 'KURT_DEEP', 'RMS_ABOVE', 'KURT_ABOVE']
    for col in beklenen_sutunlar:
        if col not in clean_rms_df.columns:
            print(f"    [HATA] rms.dat içinde '{col}' sütunu bulunamadı. Spiky analizi atlanıyor.")
            return master_df

    # --- 2. DEEP ve ABOVE SKORLARINI HESAPLAMA (RMS * KURTOSIS) ---
    print("    -> Deep ve Above skorları hesaplanıyor...")
    rms_deep = apply_sliding_window(clean_rms_df, 'RMS_DEEP')
    kurt_deep = apply_sliding_window(clean_rms_df, 'KURT_DEEP')
    rms_above = apply_sliding_window(clean_rms_df, 'RMS_ABOVE')
    kurt_above = apply_sliding_window(clean_rms_df, 'KURT_ABOVE')

    deep_merged = pd.merge(rms_deep, kurt_deep, on=['RCV_NO', 'FILE_NO'])
    deep_merged['deep_score'] = deep_merged['RMS_DEEP_score'] * deep_merged['KURT_DEEP_score']

    above_merged = pd.merge(rms_above, kurt_above, on=['RCV_NO', 'FILE_NO'])
    above_merged['above_score'] = above_merged['RMS_ABOVE_score'] * above_merged['KURT_ABOVE_score']

    # Skorları tek bir DataFrame'de birleştir (Artık spike_anal.dat'ın hafızadaki halini ürettik)
    spike_df = pd.merge(deep_merged[['FILE_NO', 'RCV_NO', 'deep_score']],
                        above_merged[['FILE_NO', 'RCV_NO', 'above_score']],
                        on=['FILE_NO', 'RCV_NO'])

    # --- 3. CALCULATE_SPIKES.PY MANTIĞI (Gruplama ve Normalizasyon) ---
    print("    -> Hasar Şiddeti (Impact Score) hesaplanıyor...")
    spike_df['is_deep_spike'] = (spike_df['deep_score'] > 0).astype(int)
    spike_df['is_above_spike'] = (spike_df['above_score'] > 0).astype(int)

    summary_df = spike_df.groupby('RCV_NO').agg(
        deep_sum=('deep_score', 'sum'),
        above_sum=('above_score', 'sum'),
        deep_spikes=('is_deep_spike', 'sum'),
        above_spikes=('is_above_spike', 'sum')
    ).reset_index()

    # Toplam spike adedi
    summary_df['number_of_spikes'] = summary_df['deep_spikes'] + summary_df['above_spikes']

    # Maksimum Değerler
    max_deep = summary_df['deep_sum'].max()
    max_above = summary_df['above_sum'].max()
    max_spikes = summary_df['number_of_spikes'].max()

    # Normalizasyon (Sıfıra bölünme korumalı)
    summary_df['deep_norm'] = summary_df['deep_sum'] / max_deep if max_deep > 0 else 0
    summary_df['above_norm'] = summary_df['above_sum'] / max_above if max_above > 0 else 0
    summary_df['spikes_norm'] = summary_df['number_of_spikes'] / max_spikes if max_spikes > 0 else 0

    # IMPACT SCORE Hesabı
    summary_df['impact_score'] = summary_df['deep_norm'] + summary_df['above_norm'] + summary_df['spikes_norm']

    # Eşik değeri kontrolü
    summary_df['is_spike'] = summary_df['impact_score'] > threshold

    tespit_edilen_spike = 0

    # --- 4. SONUÇLARI MASTER DATAFRAME'E YAZDIRMA ---
    for _, row in summary_df.iterrows():
        idx = master_df[master_df['RCV_NO'] == row['RCV_NO']].index
        if len(idx) > 0:
            # UI'de (4. Sütunda) göstermek için puanı kaydet
            master_df.loc[idx, 'SPIKE_SCORE'] = row['impact_score']

            # Kanal 'Normal' ise ve hasar eşiğini aştıysa onu 'Spike' olarak etiketle
            if row['is_spike'] and master_df.loc[idx[0], 'CATEGORY'] == 'Normal':
                master_df.loc[idx, 'CATEGORY'] = 'Spike'
                tespit_edilen_spike += 1

    print(f"    Tespit edilen Spiky Channel sayısı: {tespit_edilen_spike} (Hasar Eşiği: {threshold})")

    return master_df