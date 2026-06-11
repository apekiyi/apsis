import numpy as np
from scipy.signal import butter, filtfilt


class SeismicFilter:
    """
    Sismik veriler için temel sinyal işleme kütüphanesi.
    """

    @staticmethod
    def bandpass(data, lowcut, highcut, fs, order=4):
        """
        Butterworth Bandpass filtresi uygular.

        :param data: 2D Numpy Array (ntr, ns)
        :param lowcut: Alt kesim frekansı (Hz)
        :param highcut: Üst kesim frekansı (Hz)
        :param fs: Örnekleme frekansı (Hz) -> (1 / (sample_int / 1000))
        :param order: Filtre dikliği (Genelde 4 veya 8)
        """
        nyq = 0.5 * fs
        low = lowcut / nyq
        high = highcut / nyq

        # Filtre katsayılarını hesapla
        b, a = butter(order, [low, high], btype='band')

        # Her bir izi (trace) tek tek filtrele
        # filtfilt: Faz kayması yapmayan (zero-phase) filtreleme sağlar
        filtered_data = np.zeros_like(data)
        for i in range(data.shape[0]):
            filtered_data[i, :] = filtfilt(b, a, data[i, :])

        return filtered_data

    @staticmethod
    def get_fs(sample_int_ms):
        """
        SEG-D'den gelen sample_int (ms) değerini Hz'e çevirir.
        Örn: 2ms -> 500 Hz
        """
        if sample_int_ms <= 0:
            return 500.0  # Varsayılan
        return 1000.0 / sample_int_ms