import numpy as np
import os
import re

class SegdReader:
    def __init__(self):
        self.sample_int = 0.0
        self.file_number = 0
        self.sp_number = 0
        self.water_depth = 0.0
        self.ns = 0
        self.record_length = 0
        self.chan_sets = []

    def _hex_dec_java(self, hex_str):
        try:
            return int(hex_str, 16)
        except ValueError:
            return 0

    def read_segd(self, filename):
        if not os.path.exists(filename):
            return None

        with open(filename, 'rb') as f:
            data = f.read()

        gh1_hex = data[0:32].hex()
        sp_flag_hex = gh1_hex[0:4]
        add_blocks = int(gh1_hex[22:23])
        self.sample_int = self._hex_dec_java(gh1_hex[44:46]) / 16.0
        num_chan_sets = int(gh1_hex[56:58])
        extend_flag_hex = gh1_hex[60:62]
        extern_flag_hex = gh1_hex[62:64]

        gh2_hex = data[32:64].hex()
        if sp_flag_hex == "ffff":
            self.file_number = self._hex_dec_java(gh2_hex[0:6])
        else:
            self.file_number = int(sp_flag_hex)

        if extend_flag_hex == "ff":
            extended_blocks = self._hex_dec_java(gh2_hex[10:14])
        else:
            extended_blocks = int(extend_flag_hex)

        if extern_flag_hex == "ff":
            external_blocks = self._hex_dec_java(gh2_hex[14:18])
        else:
            external_blocks = int(extern_flag_hex)

        rl_hex = gh1_hex[51:54]
        if rl_hex == "fff":
            self.record_length = self._hex_dec_java(gh2_hex[28:34])
        else:
            self.record_length = int(float(rl_hex) * 102.4)

        gh3_hex = data[64:96].hex()
        self.sp_number = self._hex_dec_java(gh3_hex[16:22])
        self.ns = int(self.record_length / self.sample_int) if self.sample_int > 0 else 0

        chan_pos = (add_blocks + 1) * 32
        self.chan_sets = []
        for i in range(num_chan_sets):
            cs_hex = data[chan_pos: chan_pos + 32].hex()
            ch_count = int(cs_hex[16:20])
            ch_type = int(cs_hex[20:21])
            num_ext = int(cs_hex[57:58])
            self.chan_sets.append({
                'count': ch_count,
                'is_seismic': (ch_type == 1),
                'num_ext': num_ext,
            })
            chan_pos += 32

        # --- Water Depth Okuma ($1 tag bazlı) ---
        ext_start = chan_pos + (extended_blocks * 32)
        if external_blocks > 0:
            ext_data = data[ext_start : ext_start + (external_blocks * 32)]
            try:
                # Sadece '$' işaretini arıyoruz
                tag_idx = ext_data.find(b"$")

                if tag_idx != -1:
                    # $ işaretinden sonraki 80. ve 100. byte'lar arasını al
                    target_area = ext_data[tag_idx + 80: tag_idx + 100].decode('ascii', errors='ignore')

                    # Ondalıklı sayıyı regex ile bul
                    match = re.search(r"(\d+\.\d+)", target_area)
                    self.water_depth = float(match.group(1)) if match else 0.0
                else:
                    self.water_depth = 0.0

            except Exception as e:
                # Hata yakalamayı spesifik hale getirmek her zaman daha güvenlidir
                self.water_depth = 0.0



        current_offset = ext_start + (external_blocks * 32)
        total_file_size1 = current_offset
        for c_set in self.chan_sets:
            ext = c_set['num_ext']
            if c_set['count'] > 0:
                total_file_size1 += (20 + (32 * ext) + ((self.ns+1) * 4)) * c_set['count']

        if total_file_size1 == len(data):
            self.ns += 1

        all_traces = []
        sample_size = 4
        for c_set in self.chan_sets:
            for _ in range(c_set['count']):
                tr_hex = data[current_offset: current_offset + 20].hex()
                c = int(tr_hex[19:20])
                data_start = current_offset + 20 + (c * 32)
                data_end = data_start + (self.ns * sample_size)

                if c_set['is_seismic']:
                    trace_raw = data[data_start:data_end]
                    if len(trace_raw) == (self.ns * sample_size):
                        trace_data = np.frombuffer(trace_raw, dtype='>f4').copy()
                        all_traces.append(trace_data)

                current_offset += 20 + (c * 32) + (self.ns * sample_size)

        return np.array(all_traces) if all_traces else np.empty((0, 0))