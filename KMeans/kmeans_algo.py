import os
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec  # <-- Tiff'i bölmek için eklendi


def process_bad_trace():
    """Bad Trace verisini OUTPUT/rms.dat'tan okur,
    OUTPUT/dead.dat ve output_figures/ altına çıktıları kaydeder."""

    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    OUTPUT_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "OUTPUT"))
    FIGURES_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "output_figures"))

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)

    GIRDI_YOLU = os.path.join(OUTPUT_DIR, "rms.dat")
    CIKTI_DAT = os.path.join(OUTPUT_DIR, "dead.dat")
    CIKTI_FIG = os.path.join(FIGURES_DIR, "FigX_Dead_Channels_PCA.tif")

    if not os.path.exists(GIRDI_YOLU):
        return None, None, None, f"[HATA] Girdi dosyası bulunamadı: OUTPUT/rms.dat"

    try:
        df = pd.read_csv(GIRDI_YOLU, sep=r'\s+', engine='python')

        kanal_ozet = df.groupby('RCV_NO').agg(
            RMS_ABOVE_mean=('RMS_ABOVE', 'mean'),
            RMS_ABOVE_std=('RMS_ABOVE', 'std'),
            RMS_BELOW_mean=('RMS_BELOW', 'mean'),
            RMS_BELOW_std=('RMS_BELOW', 'std'),
            RMS_DEEP_mean=('RMS_DEEP', 'mean'),
            RMS_DEEP_std=('RMS_DEEP', 'std'),
            N_KAYIT=('RMS_ABOVE', 'count'),
        ).reset_index()
        kanal_ozet = kanal_ozet.fillna(0)

        ozellikler = ['RMS_ABOVE_mean', 'RMS_ABOVE_std', 'RMS_BELOW_mean', 'RMS_BELOW_std', 'RMS_DEEP_mean',
                      'RMS_DEEP_std']
        log_ozellikler = []
        for sutun in ozellikler:
            ls = f'log_{sutun}'
            kanal_ozet[ls] = np.log1p(kanal_ozet[sutun])
            log_ozellikler.append(ls)

        scaler = StandardScaler()
        X = scaler.fit_transform(kanal_ozet[log_ozellikler])

        silhouette_skorlari = {}
        for k in range(2, 9):
            km_test = KMeans(n_clusters=k, random_state=42, n_init=20)
            lbl = km_test.fit_predict(X)
            silhouette_skorlari[k] = silhouette_score(X, lbl)

        optimal_k = max(silhouette_skorlari, key=silhouette_skorlari.get)

        kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=20)
        kanal_ozet['Cluster'] = kmeans.fit_predict(X)

        kanal_ozet['combined_mean'] = kanal_ozet['RMS_ABOVE_mean'] + kanal_ozet['RMS_BELOW_mean'] + kanal_ozet[
            'RMS_DEEP_mean']
        dead_kume_idx = int(kanal_ozet.groupby('Cluster')['combined_mean'].mean().idxmin())

        noisy_kume_idx = None
        if optimal_k >= 3:
            noisy_kume_idx = int(kanal_ozet.groupby('Cluster')['combined_mean'].mean().idxmax())

        rms_esik = kanal_ozet['combined_mean'].quantile(0.02)
        kanal_ozet['is_dead'] = (
                    (kanal_ozet['Cluster'] == dead_kume_idx) & (kanal_ozet['combined_mean'] <= rms_esik * 10))

        kanal_ozet['is_noisy'] = False
        if noisy_kume_idx is not None:
            kanal_ozet['is_noisy'] = (kanal_ozet['Cluster'] == noisy_kume_idx)

        kanal_ozet['CATEGORY'] = 'Normal'
        kanal_ozet.loc[kanal_ozet['is_dead'], 'CATEGORY'] = 'Dead'
        kanal_ozet.loc[kanal_ozet['is_noisy'], 'CATEGORY'] = 'Very Noisy'

        pca = PCA(n_components=3)
        pca_sonuc = pca.fit_transform(X)
        kanal_ozet['PCA1'] = pca_sonuc[:, 0]
        kanal_ozet['PCA2'] = pca_sonuc[:, 1]

        rapor_kanallar = kanal_ozet[kanal_ozet['CATEGORY'] != 'Normal'].copy()
        cikti_df = rapor_kanallar[
            ['RCV_NO', 'CATEGORY', 'RMS_ABOVE_mean', 'RMS_BELOW_mean', 'RMS_DEEP_mean', 'RMS_ABOVE_std',
             'RMS_BELOW_std', 'RMS_DEEP_std', 'combined_mean', 'N_KAYIT']].copy()
        cikti_df.columns = ['RCV_NO', 'CATEGORY', 'RMS_ABOVE_mean', 'RMS_BELOW_mean', 'RMS_DEEP_mean', 'RMS_ABOVE_std',
                            'RMS_BELOW_std', 'RMS_DEEP_std', 'COMBINED_MEAN', 'N_RECORDS']

        with open(CIKTI_DAT, 'w') as f:
            f.write("# Dead & Noisy Channel Analysis Output\n")
            f.write(f"# Kaynak Girdi: OUTPUT/rms.dat\n")
            f.write("#\n")
            f.write(cikti_df.to_string(index=False))

        # --- YENİ TIFF KAYDETME BÖLÜMÜ ---
        plt.switch_backend('Agg')
        fig = plt.figure(figsize=(14, 6))  # Genişliği artırdık ki iki grafik yan yana sığsın
        gs = gridspec.GridSpec(1, 2, figure=fig, wspace=0.25)  # 1 Satır 2 Sütun

        # 1. Grafik: PCA Scatter
        ax1 = fig.add_subplot(gs[0])
        for i in range(optimal_k):
            sub = kanal_ozet[kanal_ozet['Cluster'] == i]

            # Dinamik etiketleme
            if i == dead_kume_idx:
                label = f'Cluster {i} (Dead) ({len(sub)})'
                ax1.scatter(sub['PCA1'], sub['PCA2'], c='black', marker='X', s=120, edgecolors='red', label=label)
            elif noisy_kume_idx is not None and i == noisy_kume_idx:
                label = f'Cluster {i} (Very Noisy) ({len(sub)})'
                ax1.scatter(sub['PCA1'], sub['PCA2'], c='red', marker='*', s=150, edgecolors='black', label=label)
            else:
                label = f'Cluster {i} (Normal) ({len(sub)})'
                ax1.scatter(sub['PCA1'], sub['PCA2'], alpha=0.65, label=label)

        ax1.set_title("K-Means Dead Channels PCA")
        ax1.set_xlabel("PCA 1")
        ax1.set_ylabel("PCA 2")
        ax1.legend(loc="best")

        # 2. Grafik: Silhouette Score
        ax2 = fig.add_subplot(gs[1])
        ks_list = list(silhouette_skorlari.keys())
        vals_list = list(silhouette_skorlari.values())
        bar_colors = ['#d62728' if k == optimal_k else '#aec7e8' for k in ks_list]

        ax2.bar(ks_list, vals_list, color=bar_colors, edgecolor='black')
        ax2.set_xlabel('Number of Clusters (k)')
        ax2.set_ylabel('Silhouette Score')
        ax2.set_title('Optimal k Selection')
        ax2.set_xticks(ks_list)

        plt.savefig(CIKTI_FIG, format='tiff', dpi=300, bbox_inches='tight', pil_kwargs={"compression": "tiff_lzw"})
        plt.close(fig)

        return kanal_ozet, optimal_k, silhouette_skorlari, None

    except Exception as e:
        return None, None, None, f"[HATA] Hesaplama sırasında bir sorun oluştu:\n{str(e)}"