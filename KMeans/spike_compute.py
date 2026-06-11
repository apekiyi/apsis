import os
import pandas as pd


def calculate_spike_scores(threshold=0.25):
    """
    spike_anal.dat dosyasını okuyarak kanalların impact skorlarını hesaplar.
    Belirlenen threshold değerinin üzerindeki kanalları tespit eder.
    """
    base_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(base_dir)
    spike_anal_path = os.path.join(project_dir, "OUTPUT", "spike_anal.dat")

    if not os.path.exists(spike_anal_path):
        return None, f"[HATA] Spike veri dosyası bulunamadı: {spike_anal_path}"

    df = pd.read_csv(spike_anal_path, sep='\t')

    # Skorları 0'dan büyük olanları spike olarak işaretle
    df['is_deep_spike'] = (df['deep_score'] > 0).astype(int)
    df['is_above_spike'] = (df['above_score'] > 0).astype(int)

    # Kanal bazında grupla
    summary_df = df.groupby('RCV_NO').agg(
        deep_sum=('deep_score', 'sum'),
        above_sum=('above_score', 'sum'),
        deep_spikes=('is_deep_spike', 'sum'),
        above_spikes=('is_above_spike', 'sum')
    ).reset_index()

    summary_df['number_of_spikes'] = summary_df['deep_spikes'] + summary_df['above_spikes']

    # Normalizasyon işlemleri
    max_deep = summary_df['deep_sum'].max()
    max_above = summary_df['above_sum'].max()
    max_spikes = summary_df['number_of_spikes'].max()

    summary_df['deep_norm'] = summary_df['deep_sum'] / max_deep if max_deep > 0 else 0
    summary_df['above_norm'] = summary_df['above_sum'] / max_above if max_above > 0 else 0
    summary_df['spikes_norm'] = summary_df['number_of_spikes'] / max_spikes if max_spikes > 0 else 0

    # Impact Skoru
    summary_df['impact_score'] = summary_df['deep_norm'] + summary_df['above_norm'] + summary_df['spikes_norm']

    # Threshold kontrolü
    summary_df['is_spike'] = summary_df['impact_score'] > threshold

    # Sadece gerekli sütunları döndür
    return summary_df[['RCV_NO', 'impact_score', 'is_spike']], None