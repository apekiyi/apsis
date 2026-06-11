import pandas as pd
import numpy as np
import os
import warnings

os.environ["OMP_NUM_THREADS"] = "1"
warnings.filterwarnings("ignore")

from sklearn.cluster import KMeans
from sklearn.preprocessing import RobustScaler

# --- DOSYA YOLU ---
output_dir = os.path.join("..", "OUTPUT")
spike_anal_path = os.path.join(output_dir, "spike_anal.dat")


def classify_spike_channels():
    print(f"Veri okunuyor: {spike_anal_path} ...\n")

    # 1. Veriyi Oku
    df = pd.read_csv(spike_anal_path, sep='\t')

    # 2. Kanal Bazlı Özellik Çıkarımı
    df['total_score'] = df['deep_score'] + df['above_score']
    df['is_spike'] = (df['total_score'] > 0).astype(int)

    kanal_ozet = df.groupby('RCV_NO').agg(
        total_score_sum=('total_score', 'sum'),
        max_score=('total_score', 'max'),
        spike_count=('is_spike', 'sum')
    ).reset_index()

    # Eğer veride hiç spike yoksa işlemi sonlandır
    if kanal_ozet['spike_count'].sum() == 0:
        print("Mükemmel Haber: Veride hiçbir spike tespit edilmedi. Tüm kanallar NORMAL.")
        return

    # 3. Ölçeklendirme (Uç değerlere dirençli RobustScaler)
    features = ['total_score_sum', 'max_score', 'spike_count']
    X = RobustScaler().fit_transform(kanal_ozet[features])

    # 4. K-Means (k=2) ile Kümeleme
    print("K-Means (k=2) uygulanıyor...")
    kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
    kanal_ozet['Cluster'] = kmeans.fit_predict(X)

    # 5. Otomatik Etiketleme (Hangi küme Spike?)
    # Kümelerin ortalama 'total_score_sum' değerlerine bakıyoruz
    cluster_means = kanal_ozet.groupby('Cluster')['total_score_sum'].mean()
    spike_cluster_id = cluster_means.idxmax()  # Skoru yüksek olan küme Spike'tır

    # 'CATEGORY' sütununu oluştur ve doldur
    kanal_ozet['CATEGORY'] = np.where(kanal_ozet['Cluster'] == spike_cluster_id, 'Spike', 'Normal')

    # Etkileşim Skoru (Sıralama için)
    kanal_ozet['impact_score'] = kanal_ozet['total_score_sum'] * kanal_ozet['spike_count']

    # 6. Sonuçları Görüntüleme
    normal_kanallar = kanal_ozet[kanal_ozet['CATEGORY'] == 'Normal']
    spike_kanallar = kanal_ozet[kanal_ozet['CATEGORY'] == 'Spike'].sort_values('impact_score', ascending=False)

    print("\n" + "=" * 50)
    print(" SINIFLANDIRMA SONUÇLARI")
    print("=" * 50)
    print(f"✅ NORMAL Kanal Sayısı : {len(normal_kanallar)}")
    print(f"⚠️ SPIKE Kanal Sayısı  : {len(spike_kanallar)}")
    print("-" * 50)

    if len(spike_kanallar) > 0:
        print(f"\nTESPİT EDİLEN SPIKE KANALLARI (En kötüden iyiye):")
        print(f"{'RCV_NO':<10} | {'Total Score':<15} | {'Spike Count':<15}")
        print("-" * 45)

        for _, row in spike_kanallar.iterrows():
            print(f"{int(row['RCV_NO']):<10} | {row['total_score_sum']:<15.4f} | {int(row['spike_count']):<15}")

    return kanal_ozet


if __name__ == "__main__":
    result_df = classify_spike_channels()