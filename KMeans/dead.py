import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score


def analyze_dead_channels(rms, master_df):
    print("\n[1] Ölü (Dead) ve Çok Gürültülü Kanallar Aranıyor (Hepsi 'Dead' olarak etiketlenecek)...")
    silhouette_records = []

    kanal_ozet = rms.groupby('RCV_NO').agg(
        RMS_ABOVE_mean=('RMS_ABOVE', 'mean'),
        RMS_BELOW_mean=('RMS_BELOW', 'mean'),
        RMS_DEEP_mean=('RMS_DEEP', 'mean'),
        RMS_ABOVE_std=('RMS_ABOVE', 'std'),
        RMS_BELOW_std=('RMS_BELOW', 'std'),
        RMS_DEEP_mean_std=('RMS_DEEP', 'std')
    ).reset_index().fillna(0)

    kanal_ozet.rename(columns={'RMS_DEEP_mean_std': 'RMS_DEEP_std'}, inplace=True)
    ozellikler = ['RMS_ABOVE_mean', 'RMS_ABOVE_std', 'RMS_BELOW_mean', 'RMS_BELOW_std', 'RMS_DEEP_mean', 'RMS_DEEP_std']

    log_ozellikler = []
    for sutun in ozellikler:
        ls = f'log_{sutun}'
        kanal_ozet[ls] = np.log1p(kanal_ozet[sutun])
        log_ozellikler.append(ls)

    scaler_dead = StandardScaler()
    X_dead = scaler_dead.fit_transform(kanal_ozet[log_ozellikler])

    # --- SİLHOUETTE VE K=1 EŞİKLEME MANTIĞI ---
    best_k, best_score = 1, -1  # Başlangıçta 1 küme (hepsi normal) varsayıyoruz
    dead_sil_dict = {}

    for k in range(2, 9):
        lbl = KMeans(n_clusters=k, random_state=42, n_init=20).fit_predict(X_dead)
        score = silhouette_score(X_dead, lbl)
        dead_sil_dict[k] = score
        if score > best_score:
            best_k_temp, best_score = k, score

    sil_esigi = 0.5

    if best_score < sil_esigi:
        best_k = 1
        print(
            f"    [Bilgi] Belirgin bir kümeleşme bulunamadı (Max Skor: {best_score:.2f}). Tüm kanallar temiz (k=1) kabul ediliyor.")
        kanal_ozet['Cluster'] = 0
    else:
        best_k = best_k_temp
        kmeans_dead = KMeans(n_clusters=best_k, random_state=42, n_init=20)
        kanal_ozet['Cluster'] = kmeans_dead.fit_predict(X_dead)

    for k, v in dead_sil_dict.items():
        silhouette_records.append({'STAGE': 'DEAD', 'K': k, 'SCORE': v})

    kanal_ozet['combined_mean'] = kanal_ozet['RMS_ABOVE_mean'] + kanal_ozet['RMS_BELOW_mean'] + kanal_ozet[
        'RMS_DEEP_mean']

    # --- DEAD VE VERY NOISY KANAL TESPİTİ ---
    kanal_ozet['is_dead'] = False
    kanal_ozet['is_very_noisy'] = False

    if best_k != 1:
        # 1. Klasik DEAD (Ölü) Kanal Tespiti (En düşük enerjili küme)
        dead_kume_idx = int(kanal_ozet.groupby('Cluster')['combined_mean'].mean().idxmin())
        rms_esik = kanal_ozet['combined_mean'].quantile(0.02)
        kanal_ozet['is_dead'] = (kanal_ozet['Cluster'] == dead_kume_idx) & (
                    kanal_ozet['combined_mean'] <= rms_esik * 10)

        # 2. VERY NOISY (Çok Gürültülü) Kanal Tespiti (K > 2 ise çalışır)
        if best_k > 2:
            very_noisy_kume_idx = int(kanal_ozet.groupby('Cluster')['combined_mean'].mean().idxmax())
            rms_ust_esik = kanal_ozet['combined_mean'].quantile(0.98)

            kanal_ozet['is_very_noisy'] = (kanal_ozet['Cluster'] == very_noisy_kume_idx) & (
                        kanal_ozet['combined_mean'] >= rms_ust_esik * 0.5)

    # İKİ SINIFI TEK BİR "DEAD" LİSTESİNDE BİRLEŞTİRİYORUZ
    dead_kanallar = kanal_ozet[kanal_ozet['is_dead'] | kanal_ozet['is_very_noisy']]['RCV_NO'].tolist()

    pca_dead = PCA(n_components=2).fit_transform(X_dead)
    kanal_ozet['DEAD_PCA1'] = pca_dead[:, 0]
    kanal_ozet['DEAD_PCA2'] = pca_dead[:, 1]

    # --- MASTER DF GÜNCELLEMESİ ---
    for _, row in kanal_ozet.iterrows():
        idx = master_df[master_df['RCV_NO'] == row['RCV_NO']].index
        master_df.loc[idx, 'DEAD_PCA1'] = row['DEAD_PCA1']
        master_df.loc[idx, 'DEAD_PCA2'] = row['DEAD_PCA2']
        master_df.loc[idx, 'DEAD_CLUSTER'] = row['Cluster']

        # Eğer kanal ölü veya çok gürültülü ise, ana tabloda doğrudan "Dead" olarak etiketle
        if row['is_dead'] or row['is_very_noisy']:
            master_df.loc[idx, 'CATEGORY'] = 'Dead'

    print(f"    Tespit edilen toplam Dead Channel sayısı (Ölü + Aşırı Gürültülü): {len(dead_kanallar)}")

    return master_df, silhouette_records