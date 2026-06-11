import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import warnings

warnings.filterwarnings("ignore")

# --- DOSYA YOLLARI ---
output_dir = os.path.join("..", "OUTPUT")
spike_anal_path = os.path.join(output_dir, "spike_anal.dat")
tiff_output_path = os.path.join(output_dir, "critical_spikes.tiff")


def save_high_res_tiff(threshold=0.25):
    print(f"Veri okunuyor: {spike_anal_path} ...")

    # 1. Veri Hazırlığı ve Normalizasyon (Aynı Mantık)
    df = pd.read_csv(spike_anal_path, sep='\t')
    df['is_deep_spike'] = (df['deep_score'] > 0).astype(int)
    df['is_above_spike'] = (df['above_score'] > 0).astype(int)

    summary_df = df.groupby('RCV_NO').agg(
        deep_sum=('deep_score', 'sum'),
        above_sum=('above_score', 'sum'),
        deep_spikes=('is_deep_spike', 'sum'),
        above_spikes=('is_above_spike', 'sum')
    ).reset_index()

    summary_df['number_of_spikes'] = summary_df['deep_spikes'] + summary_df['above_spikes']

    max_deep = summary_df['deep_sum'].max()
    max_above = summary_df['above_sum'].max()
    max_spikes = summary_df['number_of_spikes'].max()

    summary_df['deep_norm'] = summary_df['deep_sum'] / max_deep if max_deep > 0 else 0
    summary_df['above_norm'] = summary_df['above_sum'] / max_above if max_above > 0 else 0
    summary_df['spikes_norm'] = summary_df['number_of_spikes'] / max_spikes if max_spikes > 0 else 0

    summary_df['impact_score'] = summary_df['deep_norm'] + summary_df['above_norm'] + summary_df['spikes_norm']

    # 2. "NORMAL" OLANLARI AT (Eşiğin üstündekileri filtrele ve sırala)
    plot_df = summary_df[summary_df['impact_score'] > threshold].copy()
    plot_df = plot_df.sort_values(by='impact_score', ascending=False)

    if plot_df.empty:
        print(f"\n✅ Harika! Impact skoru {threshold}'ten büyük hiçbir kritik kanal bulunamadı. Çizim yapılmadı.")
        return

    # Görselleştirme Hazırlığı
    x_labels = plot_df['RCV_NO'].astype(int).astype(str).tolist()
    scores = plot_df['impact_score'].tolist()

    # --- 3. YÜKSEK ÇÖZÜNÜRLÜKLÜ ÇİZİM AYARLARI ---
    # Makale standartlarında temiz bir grid stili
    plt.style.use('seaborn-v0_8-whitegrid')

    # 300 DPI ve geniş bir tuval (16x8)
    fig, ax = plt.subplots(figsize=(16, 8), dpi=300)

    # Renk paleti ayarları (Açık sarıdan koyu kırmızıya estetik bir geçiş)
    norm = mcolors.Normalize(vmin=threshold, vmax=3.0)
    cmap = cm.get_cmap('YlOrRd')

    # Sütunları çizdir
    bars = ax.bar(x_labels, scores, edgecolor='black', linewidth=1.2, width=0.7)

    for bar, score in zip(bars, scores):
        bar.set_color(cmap(norm(score)))
        bar.set_edgecolor('black')  # Sütun kenarlarını siyah çizgi ile belirginleştir

    # --- ETİKETLER VE TİPOGRAFİ ---
    ax.set_title(f'Kritik Sismik Kanallar (Impact Score > {threshold})', fontsize=18, fontweight='bold', pad=20)
    ax.set_xlabel('Kanal Numarası (RCV_NO)', fontsize=14, labelpad=10)
    ax.set_ylabel('Impact Score (Max 3.0)', fontsize=14, labelpad=10)

    # Eksen yazıları
    plt.xticks(rotation=90, fontsize=10, fontweight='medium')
    plt.yticks(fontsize=12)
    ax.set_ylim(0, 3.0)

    # Renk skalası (Colorbar) estetiği
    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    cbar = fig.colorbar(sm, ax=ax, pad=0.02)
    cbar.set_label('Hasar Şiddeti (Max 3.0)', fontsize=12, labelpad=15, fontweight='bold')
    cbar.ax.tick_params(labelsize=10)

    # Düzeni sıkılaştır (Boşlukları al)
    plt.tight_layout()

    # --- 4. TIFF OLARAK KAYDETME ---
    # LZW sıkıştırması TIFF kalitesini bozmadan dosya boyutunu makul seviyede tutar
    plt.savefig(tiff_output_path, format='tiff', dpi=300, bbox_inches='tight', pil_kwargs={"compression": "tiff_lzw"})

    print(f"\n>> Çizim Tamamlandı!")
    print(f">> Yüksek Çözünürlüklü TIFF Dosyası Kaydedildi: {os.path.abspath(tiff_output_path)}")


if __name__ == "__main__":
    save_high_res_tiff(threshold=0.25)