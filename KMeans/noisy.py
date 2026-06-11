import pandas as pd
import numpy as np
from scipy.ndimage import median_filter
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import silhouette_score


def hesapla_mad_z_skoru_1d(arr_2d, pencere_boyutu):
    arr_1d = arr_2d.ravel()
    # NaN değerleri genel medyan ile doldur (hesaplama çökmesin diye)
    arr_filled = np.nan_to_num(arr_1d, nan=np.nanmedian(arr_1d))

    # Kayan pencere medyanı ve MAD hesaplaması
    med_arr = median_filter(arr_filled, size=pencere_boyutu, mode='reflect')
    abs_diff = np.abs(arr_filled - med_arr)
    mad_arr = median_filter(abs_diff, size=pencere_boyutu, mode='reflect')

    # SIFIRA BÖLME (1. KANAL PATLAMA) KORUMASI
    # MAD aşırı küçükse (1e-4'ten küçük), paydayı sıfır kabul edip yapay patlamaları önlüyoruz.
    z_skoru_1d = np.zeros_like(arr_filled)
    gecerli_mad_mask = mad_arr > 1e-4  # Sadece MAD'in geçerli bir büyüklükte olduğu yerleri hesapla

    z_skoru_1d[gecerli_mad_mask] = (arr_filled[gecerli_mad_mask] - med_arr[gecerli_mad_mask]) / (
                mad_arr[gecerli_mad_mask] * 1.4826)

    # Başlangıçta NaN olan yerleri tekrar NaN yap ki Z-skoru yanlış değerlendirilmesin
    z_skoru_1d[np.isnan(arr_1d)] = np.nan

    return z_skoru_1d.reshape(arr_2d.shape)


def zigzag_matris_olustur(df_subset):
    atis_sirasi = sorted(df_subset['FILE_NO'].unique())
    n_atis = len(atis_sirasi)
    n_kanal = df_subset.groupby('FILE_NO').size().max()

    above_arr = np.full((n_atis, n_kanal), np.nan)
    deep_arr = np.full((n_atis, n_kanal), np.nan)
    rcvno_mat = np.full((n_atis, n_kanal), np.nan)

    for idx, file_no in enumerate(atis_sirasi):
        blok = df_subset[df_subset['FILE_NO'] == file_no].sort_values('RCV_NO').reset_index(drop=True)
        if idx % 2 == 1:
            blok = blok.iloc[::-1].reset_index(drop=True)
        k = len(blok)
        above_arr[idx, :k] = blok['RMS_ABOVE'].values
        deep_arr[idx, :k] = blok['RMS_DEEP'].values
        rcvno_mat[idx, :k] = blok['RCV_NO'].values

    rcvno_mat_uz = rcvno_mat.copy()
    for idx in range(n_atis):
        if idx % 2 == 1:
            valid_len = np.count_nonzero(~np.isnan(rcvno_mat_uz[idx, :]))
            rcvno_mat_uz[idx, :valid_len] = rcvno_mat_uz[idx, :valid_len][::-1]

    return above_arr, deep_arr, rcvno_mat, rcvno_mat_uz, n_atis, n_kanal


def analyze_noisy_channels(rms, master_df, WINDOW_SIZES, K_VALUES):
    print("\n[3] Gürültülü (Noisy) Kanallar Aranıyor (Dead+Weak kanallar dışlanıyor)...")
    silhouette_records = []

    aktif_kanallar = master_df[master_df['CATEGORY'] == 'Normal']['RCV_NO'].tolist()
    rms_n = rms[rms['RCV_NO'].isin(aktif_kanallar)].copy()

    if rms_n.empty:
        return master_df, silhouette_records

    above_arr, deep_arr, rcvno_mat, rcvno_mat_uz, n_atis, n_kanal = zigzag_matris_olustur(rms_n)
    best_silhouette, best_w, best_k, best_skor_df, best_X = -1.0, None, None, None, None
    best_sil_dict_noisy = {}

    for w in WINDOW_SIZES:
        above_z = hesapla_mad_z_skoru_1d(above_arr, w)
        deep_z = hesapla_mad_z_skoru_1d(deep_arr, w)

        for idx in range(n_atis):
            if idx % 2 == 1:
                valid_len = np.count_nonzero(~np.isnan(rcvno_mat[idx, :]))
                above_z[idx, :valid_len] = above_z[idx, :valid_len][::-1]
                deep_z[idx, :valid_len] = deep_z[idx, :valid_len][::-1]

        kanal_skorlar = []
        for k_idx in range(n_kanal):
            if np.isnan(rcvno_mat_uz[0, k_idx]): continue
            rcv_no = int(rcvno_mat_uz[0, k_idx])
            kanal_skorlar.append({
                'RCV_NO': rcv_no,
                'ABOVE_Z_SKOR': np.nanmedian(above_z[:, k_idx]),
                'DEEP_Z_SKOR': np.nanmedian(deep_z[:, k_idx])
            })

        skor_df = pd.DataFrame(kanal_skorlar).dropna()
        if skor_df.empty: continue

        X = RobustScaler().fit_transform(skor_df[['ABOVE_Z_SKOR', 'DEEP_Z_SKOR']])

        w_sil_dict = {}
        for k in K_VALUES:
            lbl = KMeans(n_clusters=k, random_state=42, n_init=20).fit_predict(X)
            score = silhouette_score(X, lbl)
            w_sil_dict[k] = score

        if w_sil_dict:
            max_k = max(w_sil_dict, key=w_sil_dict.get)
            max_score = w_sil_dict[max_k]

            if max_score > best_silhouette:
                best_silhouette = max_score
                best_w = w
                best_k = max_k
                best_skor_df = skor_df.copy()
                best_X = X
                best_sil_dict_noisy = w_sil_dict

    if best_X is not None:
        for k, v in best_sil_dict_noisy.items():
            silhouette_records.append({'STAGE': 'NOISY', 'K': k, 'SCORE': v})

        # --- SİLHOUETTE EŞİKLEME MANTIĞI ---
        sil_esigi = 0.25
        best_skor_df['Z_TOTAL'] = best_skor_df['ABOVE_Z_SKOR'] + best_skor_df['DEEP_Z_SKOR']

        if best_silhouette < sil_esigi:
            print(f"    [Bilgi] Belirgin bir kümeleşme bulunamadı (Max Skor: {best_silhouette:.2f}).")
            best_skor_df['Cluster'] = 0
            noisy_kume_idx = 0
        else:
            kmeans_noisy = KMeans(n_clusters=best_k, random_state=42, n_init=20)
            best_skor_df['Cluster'] = kmeans_noisy.fit_predict(best_X)
            noisy_kume_idx = int(best_skor_df.groupby('Cluster')['Z_TOTAL'].mean().idxmax())

        # --- ALTIN KURAL (+3.5 Z-SKORU GÜVENLİK AĞI) ---
        z_esigi = 3.5

        # Hem gürültülü kümede olacak, HEM DE Z-skorlarından en az biri +3.5'e eşit veya büyük olacak
        best_skor_df['IS_NOISY'] = (best_skor_df['Cluster'] == noisy_kume_idx) & \
                                   ((best_skor_df['ABOVE_Z_SKOR'] >= z_esigi) | (
                                               best_skor_df['DEEP_Z_SKOR'] >= z_esigi))

        noisy_kanallar = best_skor_df[best_skor_df['IS_NOISY']]['RCV_NO'].tolist()

        pca_noisy = PCA(n_components=2).fit_transform(best_X)
        best_skor_df['NOISY_PCA1'] = pca_noisy[:, 0]
        best_skor_df['NOISY_PCA2'] = pca_noisy[:, 1]

        for _, row in best_skor_df.iterrows():
            idx = master_df[master_df['RCV_NO'] == row['RCV_NO']].index
            if len(idx) > 0:
                master_df.loc[idx, 'NOISY_PCA1'] = row['NOISY_PCA1']
                master_df.loc[idx, 'NOISY_PCA2'] = row['NOISY_PCA2']
                master_df.loc[idx, 'NOISY_CLUSTER'] = row['Cluster']
                master_df.loc[idx, 'NOISY_Z_TOTAL'] = row['Z_TOTAL']
                if row['IS_NOISY']:
                    master_df.loc[idx, 'CATEGORY'] = 'Noisy'

        print(f"    Tespit edilen Noisy Channel sayısı: {len(noisy_kanallar)} (Optimum w={best_w}, k={best_k})")

    return master_df, silhouette_records