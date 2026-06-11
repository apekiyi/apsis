import pandas as pd
import numpy as np
import os
import warnings
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# --- DOSYA YOLLARI ---
output_dir = os.path.join("..", "OUTPUT")
rms_path = os.path.join(output_dir, "rms.dat")
master_path = os.path.join(output_dir, "master_channels.dat")
spike_anal_path = os.path.join(output_dir, "spike_anal.dat")  # Yeni eklendi


# --- 1. ADIM: KÖTÜ KANALLARI FİLTRELEME ---
def filter_bad_channels():
    print("1. Adım: Veriler okunuyor ve kötü kanallar filtreleniyor...")
    master_df = pd.read_csv(master_path, sep='\t')
    rms_df = pd.read_csv(rms_path, sep=r'\s+')

    bad_categories = ['dead', 'weak', 'noisy', 'very noisy']
    bad_channels = master_df[master_df['CATEGORY'].str.lower().isin(bad_categories)]['RCV_NO']
    filtered_rms = rms_df[~rms_df['RCV_NO'].isin(bad_channels)].copy()

    return filtered_rms


# --- 2. ve 3. ADIM İÇİN YARDIMCI FONKSİYON (2B KAYAN PENCERE) ---
def apply_sliding_window(df, value_col):
    # Veriyi 2B matrise çeviriyoruz (X: FILE_NO, Y: RCV_NO)
    pivot_df = df.pivot(index='RCV_NO', columns='FILE_NO', values=value_col)

    rcv_indices = pivot_df.index.values
    file_indices = pivot_df.columns.values

    # NaN değerleri 0 ile dolduruyoruz
    mat = pivot_df.fillna(0).values
    rows, cols = mat.shape
    score_mat = np.zeros_like(mat, dtype=float)

    for i in range(rows):
        for j in range(cols):
            target = mat[i, j]

            if target == 0:
                score_mat[i, j] = 0
                continue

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

    # HATA ÇÖZÜMÜ: İsimlendirmeleri manuel yapıyoruz
    score_df = pd.DataFrame(score_mat, index=rcv_indices, columns=file_indices)
    score_df.index.name = 'RCV_NO'
    score_df.columns.name = 'FILE_NO'

    melted_df = score_df.reset_index().melt(id_vars='RCV_NO', var_name='FILE_NO', value_name=f'{value_col}_score')

    return melted_df


# --- 2. ve 3. ADIMLARI HESAPLAMA VE BİRLEŞTİRME ---
def calculate_spike_scores(clean_rms_df):
    print("2. Adım: Deep skorları hesaplanıyor (5x5 kayan pencere)...")
    rms_deep = apply_sliding_window(clean_rms_df, 'RMS_DEEP')
    kurt_deep = apply_sliding_window(clean_rms_df, 'KURT_DEEP')

    print("3. Adım: Above skorları hesaplanıyor (5x5 kayan pencere)...")
    rms_above = apply_sliding_window(clean_rms_df, 'RMS_ABOVE')
    kurt_above = apply_sliding_window(clean_rms_df, 'KURT_ABOVE')

    # Deep Score = a(RMS) * b(KURTOSIS)
    deep_merged = pd.merge(rms_deep, kurt_deep, on=['RCV_NO', 'FILE_NO'])
    deep_merged['deep_score'] = deep_merged['RMS_DEEP_score'] * deep_merged['KURT_DEEP_score']

    # Above Score = a(RMS) * b(KURTOSIS)
    above_merged = pd.merge(rms_above, kurt_above, on=['RCV_NO', 'FILE_NO'])
    above_merged['above_score'] = above_merged['RMS_ABOVE_score'] * above_merged['KURT_ABOVE_score']

    # Deep ve Above skorlarını birleştiriyoruz
    final_scores = pd.merge(deep_merged[['FILE_NO', 'RCV_NO', 'deep_score']],
                            above_merged[['FILE_NO', 'RCV_NO', 'above_score']],
                            on=['FILE_NO', 'RCV_NO'])

    # Orijinal veride olanları tutuyoruz
    result_df = pd.merge(clean_rms_df[['FILE_NO', 'RCV_NO']], final_scores, on=['FILE_NO', 'RCV_NO'], how='left')

    return result_df


# 4. Adım (Yeni): K-Means için Kanal Bazlı Özellik Çıkarımı (Feature Extraction)
def extract_channel_features(df):
    print("K-Means için kanalların spike istatistikleri çıkarılıyor...")

    # Her bir RCV_NO için skorların dağılımını (ortalama, maksimum, varyans) hesaplıyoruz
    channel_features = df.groupby('RCV_NO').agg(
        deep_mean=('deep_score', 'mean'),
        deep_max=('deep_score', 'max'),
        deep_std=('deep_score', 'std'),
        above_mean=('above_score', 'mean'),
        above_max=('above_score', 'max'),
        above_std=('above_score', 'std')
    ).fillna(0).reset_index()

    return channel_features


# 5. K-Means Kümeleme ve Sonuçları Yazdırma
def apply_kmeans(chan_features, n_clusters=3):
    print(f"\n5. Adım: StandardScaler ve K-Means (k={n_clusters}) uygulanıyor...")

    # RCV_NO hariç sadece hesaplanan istatistiksel özellikleri seçiyoruz
    features = chan_features.drop('RCV_NO', axis=1)

    # K-Means mesafeleri yanlış hesaplamasın diye veriyi standartlaştırıyoruz (mean=0, std=1)
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(features)

    # K-Means modelini kur ve eğit
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=20)
    clusters = kmeans.fit_predict(scaled_features)

    # Kümeleri orijinal dataframe'e ekle
    chan_features['Cluster'] = clusters

    print("\n--- KÜMELEME SONUÇLARI ---")
    # Her bir küme için içindeki RCV_NO'ları yazdırıyoruz
    for i in range(n_clusters):
        # O kümeye ait kanalların listesini al
        cluster_channels = chan_features[chan_features['Cluster'] == i]['RCV_NO'].tolist()

        # Ekrana istenilen formatta bas
        print(f"Cluster {i}: {cluster_channels}")

    return chan_features


# 6. Ekrana Çizdirme (Plot) Fonksiyonu
def visualize_clusters(chan_features, n_clusters=3):
    print("\n6. Adım: Kümeler 2B uzayda görselleştiriliyor (PCA)...")

    # Sadece hesaplanan özellikleri (PCA'ya girecek olanları) seç
    features = chan_features.drop(['RCV_NO', 'Cluster'], axis=1, errors='ignore').astype(float)

    # Çizim için veriyi tekrar standartlaştırıyoruz
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(features)

    # 6 boyutu 2 boyuta indir (Sadece çizim amaçlı)
    pca = PCA(n_components=2)
    pca_result = pca.fit_transform(scaled_features)

    # Çizim için X ve Y koordinatlarını dataframe'e ekle
    chan_features['PCA1'] = pca_result[:, 0]
    chan_features['PCA2'] = pca_result[:, 1]

    # Figür oluştur
    plt.figure(figsize=(10, 7))

    # Küme renkleri (3 küme için standart matplotlib renkleri)
    colors = ['#1f77b4', '#ff7f0e', '#d62728']

    for i in range(n_clusters):
        # İlgili kümeye ait verileri filtrele
        cluster_data = chan_features[chan_features['Cluster'] == i]

        # Dağılımı çiz
        plt.scatter(cluster_data['PCA1'], cluster_data['PCA2'],
                    label=f'Cluster {i} (n={len(cluster_data)})',
                    c=colors[i % len(colors)],
                    alpha=0.7, edgecolors='k', s=60)

    # Grafiği isimlendir
    plt.title('K-Means Kanal Spike Dağılımı (PCA İzdüşümü)', fontsize=14, fontweight='bold')

    # Eksenlere PCA varyans açıklama oranlarını yaz (Hangi eksen veriyi ne kadar temsil ediyor)
    plt.xlabel(f'PCA1 (Varyans: %{pca.explained_variance_ratio_[0] * 100:.1f})', fontsize=12)
    plt.ylabel(f'PCA2 (Varyans: %{pca.explained_variance_ratio_[1] * 100:.1f})', fontsize=12)

    plt.legend(title="Kümeler")
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()

    # Grafiği ekranda göster (Kaydetmez, pencere açar)
    plt.show()


if __name__ == "__main__":
    # 1. Filtrelemeyi çalıştır
    clean_rms_df = filter_bad_channels()

    # 2. ve 3. Spike algoritmalarını çalıştır
    final_4lu_matris = calculate_spike_scores(clean_rms_df)

    # 4 Kumeleme işlemi için hazr hale getirildi
    chan_features=extract_channel_features(final_4lu_matris)

    # 5. K-Means'i uygula ve ekrana bas
    clustered_features = apply_kmeans(chan_features, n_clusters=9)

    # 6. Grafiği çiz ve ekranda göster
    visualize_clusters(clustered_features, n_clusters=9)