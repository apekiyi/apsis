import pandas as pd
import matplotlib.pyplot as plt
import os

# --- DOSYA YOLU (Önceki kodla aynı) ---
output_dir = os.path.join("..", "OUTPUT")
spike_anal_path = os.path.join(output_dir, "spike_anal.dat")


def plot_bubble_scatter():
    print(f"Veri okunuyor ve normalize ediliyor: {spike_anal_path} ...")
    df = pd.read_csv(spike_anal_path, sep='\t')

    # 1. Normalizasyon İşlemleri (Önceki adımın aynısı)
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
    summary_df['deep_norm'] = summary_df['deep_sum'] / max_deep if max_deep > 0 else 0
    summary_df['above_norm'] = summary_df['above_sum'] / max_above if max_above > 0 else 0
    summary_df['total_score'] = summary_df['deep_norm'] + summary_df['above_norm']

    # 2. Sadece Spike Üreten Kanalları Filtrele (Temiz kanallar grafiği boğmasın)
    plot_df = summary_df[summary_df['number_of_spikes'] > 0].copy()

    if plot_df.empty:
        print("Çizilecek hiçbir spike bulunamadı!")
        return

    # --- 3. GÖRSELLEŞTİRME (BUBBLE CHART) ---
    plt.figure(figsize=(12, 10))

    # Noktaların (baloncukların) büyüklüğü total spike sayısına orantılı olsun
    # Görünürlüğü artırmak için s= ile bir katsayı çarpıyoruz (örn: * 5 veya * 10)
    sizes = plot_df['number_of_spikes'] * 15

    # Scatter plot çizimi
    scatter = plt.scatter(
        x=plot_df['deep_norm'],
        y=plot_df['above_norm'],
        s=sizes,
        c=plot_df['total_score'],  # Renk total_score'a göre
        cmap='Reds',  # Kötüye doğru kırmızılaşan palet
        alpha=0.7,  # Noktalar üst üste binerse saydam olsun
        edgecolors='black',  # Balonların etrafında siyah çizgi
        linewidth=0.5
    )

    # Sağ tarafa renk skalasını (Total Score) ekle
    cbar = plt.colorbar(scatter)
    cbar.set_label('Total Score (Deep + Above)', fontsize=12)

    # Eksen etiketleri ve başlık
    plt.title('Kanal Bazlı Spike Karakteristiği (Deep vs Above)', fontsize=15, fontweight='bold')
    plt.xlabel('Normalized DEEP Score (0 - 1)', fontsize=12)
    plt.ylabel('Normalized ABOVE Score (0 - 1)', fontsize=12)

    # Kritik kanalların numaralarını grafiğe yazdır (Sadece total_score > 1.0 olan en kötüler)
    worst_channels = plot_df[plot_df['total_score'] > 1.0]
    for index, row in worst_channels.iterrows():
        plt.text(row['deep_norm'], row['above_norm'] + 0.02,
                 str(int(row['RCV_NO'])), fontsize=9, ha='center', fontweight='bold', color='darkred')

    # Arka plana ızgara ekle
    plt.grid(True, linestyle='--', alpha=0.5)

    # X ve Y ekseni sınırlarını grafiğin tam oturması için 0 ile 1.1 arasına sabitle
    plt.xlim(-0.05, 1.1)
    plt.ylim(-0.05, 1.1)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    plot_bubble_scatter()