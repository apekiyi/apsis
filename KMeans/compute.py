"""
Master Channel Analysis Orchestrator
====================================
Tüm modülleri (Dead, Weak, Noisy, Spiky) sırasıyla çağırarak analiz sürecini yönetir.
Görselleştirme yapılmaz, ancak grafik çizimi için gerekli tüm özellikler
'master_channels.dat' dosyasına kaydedilir.
"""

import os
import warnings
import pandas as pd
import numpy as np

# Alt modülleri içe aktar (Aynı klasörde olduklarını varsayıyoruz)
try:
    from dead import analyze_dead_channels
    from weak import analyze_weak_channels
    from noisy import analyze_noisy_channels
    from spiky import analyze_spiky_channels
except ImportError:
    from KMeans.dead import analyze_dead_channels
    from KMeans.weak import analyze_weak_channels
    from KMeans.noisy import analyze_noisy_channels
    from KMeans.spiky import analyze_spiky_channels

warnings.filterwarnings("ignore")


def run_master_analysis():
    """Tüm analiz modüllerini sırasıyla çalıştırır ve arayüze DataFrame döndürür."""

    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    PROJECT_DIR = os.path.dirname(BASE_DIR)
    OUTPUT_DIR = os.path.join(PROJECT_DIR, "OUTPUT")

    RMS_YOLU = os.path.join(OUTPUT_DIR, "rms.dat")
    CIKTI_DAT = os.path.join(OUTPUT_DIR, "master_channels.dat")
    SILHOUETTE_DAT = os.path.join(OUTPUT_DIR, "silhouette_scores.dat")

    WINDOW_SIZES = [11, 21, 31, 41, 51, 61, 71]
    K_VALUES = range(2, 9)

    print("\n" + "=" * 55)
    print("  MASTER CHANNEL ANALİZİ BAŞLATILIYOR")
    print("=" * 55)

    if not os.path.exists(RMS_YOLU):
        return None, f"[HATA] Girdi dosyası bulunamadı: {RMS_YOLU}"

    print(f"[0] Veri okunuyor: {RMS_YOLU}")
    rms = pd.read_csv(RMS_YOLU, sep=r'\s+', engine='python')
    tum_kanallar = sorted(rms['RCV_NO'].unique())

    # Master DataFrame'i başlat
    master_df = pd.DataFrame({'RCV_NO': tum_kanallar})
    master_df['CATEGORY'] = 'Normal'

    # master_channels.dat dosyasına yazılacak sütunların tanımı (SPIKE_SCORE dahil)
    metrikler = [
        'DEAD_PCA1', 'DEAD_PCA2', 'DEAD_CLUSTER',
        'WEAK_PCA1', 'WEAK_PCA2', 'WEAK_CLUSTER', 'WEAK_Z_TOTAL',
        'NOISY_PCA1', 'NOISY_PCA2', 'NOISY_CLUSTER', 'NOISY_Z_TOTAL',
        'SPIKE_SCORE'
    ]

    for m in metrikler:
        master_df[m] = np.nan

    all_silhouette_records = []

    # 1. DEAD CHANNEL ANALİZİ
    master_df, dead_sil = analyze_dead_channels(rms, master_df)
    all_silhouette_records.extend(dead_sil)

    # 2. WEAK CHANNEL ANALİZİ
    master_df, weak_sil = analyze_weak_channels(rms, master_df, WINDOW_SIZES, K_VALUES)
    all_silhouette_records.extend(weak_sil)

    # 3. NOISY CHANNEL ANALİZİ
    master_df, noisy_sil = analyze_noisy_channels(rms, master_df, WINDOW_SIZES, K_VALUES)
    all_silhouette_records.extend(noisy_sil)

    # 4. SPIKY CHANNEL ANALİZİ (YENİ: rms'yi doğrudan yolluyoruz, 5x5 matrisi kendi içinde çözecek)
    master_df = analyze_spiky_channels(rms, master_df, threshold=0.25)

    # 5. MASTER ÇIKTILARI YAZDIRMA
    print(f"\n[5] Ana Çıktılar Yazılıyor...")

    master_df = master_df.round(4)
    master_df.to_csv(CIKTI_DAT, sep='\t', index=False, na_rep='NaN')
    print(f"    -> {CIKTI_DAT}")

    if all_silhouette_records:
        sil_df = pd.DataFrame(all_silhouette_records).round(4)
        sil_df.to_csv(SILHOUETTE_DAT, sep='\t', index=False)
        print(f"    -> {SILHOUETTE_DAT}")

    return master_df, None