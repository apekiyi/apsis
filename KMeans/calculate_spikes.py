import pandas as pd
import os

# --- DOSYA YOLU ---
output_dir = os.path.join("..", "OUTPUT")
spike_anal_path = os.path.join(output_dir, "spike_anal.dat")

def print_normalized_spike_summary():
    print(f"Veri okunuyor: {spike_anal_path} ...\n")

    # Dat dosyasını oku
    df = pd.read_csv(spike_anal_path, sep='\t')

    # Atış (file_no) bazında spike tespiti (0'dan büyükse 1 say)
    df['is_deep_spike'] = (df['deep_score'] > 0).astype(int)
    df['is_above_spike'] = (df['above_score'] > 0).astype(int)

    # Kanal bazında (RCV_NO) grupla ve topla
    summary_df = df.groupby('RCV_NO').agg(
        deep_sum=('deep_score', 'sum'),
        above_sum=('above_score', 'sum'),
        deep_spikes=('is_deep_spike', 'sum'),
        above_spikes=('is_above_spike', 'sum')
    ).reset_index()

    # Toplam spike adedini hesapla (Deep + Above)
    summary_df['number_of_spikes'] = summary_df['deep_spikes'] + summary_df['above_spikes']

    # --- YENİ MANTIK: 3 Değişken için Maksimum Değerleri Bul ---
    max_deep = summary_df['deep_sum'].max()
    max_above = summary_df['above_sum'].max()
    max_spikes = summary_df['number_of_spikes'].max()

    # 0-1 Arası Normalizasyon (Sıfıra bölünme hatasını engellemek için if/else yapısı)
    summary_df['deep_norm'] = summary_df['deep_sum'] / max_deep if max_deep > 0 else 0
    summary_df['above_norm'] = summary_df['above_sum'] / max_above if max_above > 0 else 0
    summary_df['spikes_norm'] = summary_df['number_of_spikes'] / max_spikes if max_spikes > 0 else 0

    # YENİ IMPACT SCORE: 3 Normalize Değerin Toplamı (Max 3.0)
    summary_df['impact_score'] = summary_df['deep_norm'] + summary_df['above_norm'] + summary_df['spikes_norm']

    # Skoru büyükten küçüğe sırala (En adil sıralama için yeni eklenen impact_score kullanılıyor)
    summary_df = summary_df.sort_values(by='impact_score', ascending=False)

    # --- TABLOYU YAZDIRMA ---
    print(f"{'rcv_no':<8} | {'deep_norm':<10} | {'above_norm':<11} | {'spikes_norm':<12} | {'number_of_spikes':<18} | {'impact_score (Max 3.0)'}")
    print("-" * 90)

    # Sonuçları ekrana bas
    for index, row in summary_df.iterrows():
        # Sadece en az 1 spike üretmiş kanalları listele
        if row['number_of_spikes'] > 0:
            print(
                f"{int(row['RCV_NO']):<8} | {row['deep_norm']:<10.4f} | {row['above_norm']:<11.4f} | {row['spikes_norm']:<12.4f} | {int(row['number_of_spikes']):<18} | {row['impact_score']:.4f}")

if __name__ == "__main__":
    print_normalized_spike_summary()