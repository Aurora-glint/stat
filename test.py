import numpy as np
from scipy.io import wavfile
from scipy.signal import stft, istft, medfilt, coherence
from scipy.ndimage import median_filter
from scipy.spatial.distance import euclidean
from scipy import stats
import warnings
import os
import pickle
from collections import defaultdict
import time
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

warnings.filterwarnings('ignore')


class CowSoundAnalyzer:
    """牛声音智能识别系统 - 基于MFCC音色特征"""

    def __init__(self):
        print("初始化牛声音智能识别系统...")
        print("支持识别: 反刍、进食、爬跨、正常叫声、痛苦叫声")
        print("支持噪音分析: 加性噪音/乘性噪音识别")

        self.mfcc_config = {
            'n_mfcc': 20,
            'timbre_range': (5, 14),
            'sample_rate': 16000
        }

        self.sound_database = self._init_sound_database()
        self.label_map = {
            'rumination': 0,
            'eating': 1,
            'mounting': 2,
            'normal_call': 3,
            'distress_call': 4,
            'unknown': 5
        }
        self.label_names = [
            '反刍', '进食', '爬跨', '正常叫声', '痛苦叫声', '未知'
        ]

    def _init_sound_database(self):
        """初始化牛声音特征数据库"""
        database = {
            'rumination': {
                'name': '反刍',
                'name_en': 'Rumination',
                'mfcc_template': None,
                'features': {
                    'expected_duration': (2.0, 8.0),
                    'rhythmic': True,
                    'zcr_range': (0.05, 0.15),
                    'spectral_flatness': (0.2, 0.4),
                    'mfcc_mean_template': [-5.2, -3.1, 2.4, 1.8, -1.2, 0.5, 0.3, -0.8, -0.2, 0.1]
                }
            },
            'eating': {
                'name': '进食',
                'name_en': 'Eating',
                'mfcc_template': None,
                'features': {
                    'expected_duration': (1.0, 5.0),
                    'rhythmic': False,
                    'zcr_range': (0.08, 0.25),
                    'spectral_flatness': (0.3, 0.5),
                    'mfcc_mean_template': [-3.5, -2.1, 3.2, 2.5, -0.8, 0.3, 0.5, -0.5, -0.1, 0.2]
                }
            },
            'mounting': {
                'name': '爬跨',
                'name_en': 'Mounting',
                'mfcc_template': None,
                'features': {
                    'expected_duration': (0.5, 3.0),
                    'rhythmic': False,
                    'zcr_range': (0.15, 0.35),
                    'spectral_flatness': (0.25, 0.45),
                    'mfcc_mean_template': [-1.2, 0.5, 5.2, 3.5, 0.5, -0.2, 0.8, 0.2, 0.3, 0.1]
                }
            },
            'normal_call': {
                'name': '正常叫声',
                'name_en': 'Normal Call',
                'mfcc_template': None,
                'features': {
                    'expected_duration': (0.3, 2.0),
                    'rhythmic': False,
                    'zcr_range': (0.1, 0.3),
                    'spectral_flatness': (0.15, 0.35),
                    'mfcc_mean_template': [-4.5, -1.8, 4.2, 2.8, -0.5, 0.2, 0.4, -0.3, 0.1, 0.1]
                }
            },
            'distress_call': {
                'name': '痛苦叫声',
                'name_en': 'Distress Call',
                'mfcc_template': None,
                'features': {
                    'expected_duration': (0.5, 3.0),
                    'rhythmic': False,
                    'zcr_range': (0.2, 0.45),
                    'spectral_flatness': (0.1, 0.3),
                    'mfcc_mean_template': [-2.8, 1.2, 6.5, 4.2, 1.2, -0.5, 1.2, 0.5, 0.4, 0.2]
                }
            }
        }
        return database

    def classify_noise_type(self, audio, sample_rate):
        """
        识别噪音类型：加性噪音(Additive) vs 乘性噪音(Multiplicative)
        """
        print("\n开始噪音类型分析...")

        frame_size = int(0.025 * sample_rate)
        hop_size = int(0.010 * sample_rate)
        n_frames = (len(audio) - frame_size) // hop_size + 1

        signal_energy = []
        noise_energy_est = []

        for i in range(min(n_frames, 200)):
            start = i * hop_size
            end = start + frame_size
            frame = audio[start:end]
            energy = np.mean(frame ** 2)
            signal_energy.append(energy)
            fft_vals = np.abs(np.fft.rfft(frame))
            high_freq_energy = np.mean(fft_vals[len(fft_vals) // 2:])
            noise_energy_est.append(high_freq_energy)

        signal_energy = np.array(signal_energy)
        noise_energy_est = np.array(noise_energy_est)
        correlation = np.corrcoef(signal_energy, noise_energy_est)[0, 1]
        amplitude_kurtosis = stats.kurtosis(audio)
        amplitude_skewness = stats.skew(audio)

        block_size = sample_rate // 10
        n_blocks = len(audio) // block_size
        block_variances = []
        for i in range(n_blocks):
            start = i * block_size
            end = (i + 1) * block_size
            block_variances.append(np.var(audio[start:end]))
        variance_cv = np.std(block_variances) / (np.mean(block_variances) + 1e-8)

        fft_all = np.abs(np.fft.rfft(audio))
        fft_db = 20 * np.log10(fft_all + 1e-8)
        spectral_fluctuation = np.std(np.diff(fft_db))

        analytic_signal = np.fft.fft(audio)
        analytic_signal[len(audio) // 2:] = 0
        envelope = np.abs(np.fft.ifft(analytic_signal))
        envelope_cv = np.std(envelope) / (np.mean(envelope) + 1e-8)

        scores = {'additive': 0, 'multiplicative': 0}
        if correlation < 0.3:
            scores['additive'] += 0.25
        elif correlation > 0.6:
            scores['multiplicative'] += 0.25
        else:
            scores['additive'] += 0.125
            scores['multiplicative'] += 0.125

        if abs(amplitude_kurtosis - 3) < 1:
            scores['additive'] += 0.2
        elif amplitude_kurtosis > 5:
            scores['multiplicative'] += 0.2
        else:
            scores['additive'] += 0.1
            scores['multiplicative'] += 0.1

        if variance_cv < 0.5:
            scores['additive'] += 0.2
        elif variance_cv > 1.0:
            scores['multiplicative'] += 0.2
        else:
            scores['additive'] += 0.1
            scores['multiplicative'] += 0.1

        if spectral_fluctuation < 5:
            scores['additive'] += 0.2
        elif spectral_fluctuation > 10:
            scores['multiplicative'] += 0.2
        else:
            scores['additive'] += 0.1
            scores['multiplicative'] += 0.1

        if envelope_cv < 0.3:
            scores['additive'] += 0.15
        elif envelope_cv > 0.6:
            scores['multiplicative'] += 0.15
        else:
            scores['additive'] += 0.075
            scores['multiplicative'] += 0.075

        noise_type = 'additive' if scores['additive'] > scores['multiplicative'] else 'multiplicative'
        confidence = max(scores['additive'], scores['multiplicative'])

        analysis = {
            'noise_type': noise_type,
            'confidence': confidence,
            'scores': scores,
            'metrics': {
                'signal_noise_correlation': correlation,
                'amplitude_kurtosis': amplitude_kurtosis,
                'amplitude_skewness': amplitude_skewness,
                'variance_cv': variance_cv,
                'spectral_fluctuation': spectral_fluctuation,
                'envelope_cv': envelope_cv
            },
            'recommendations': self._get_noise_recommendations(noise_type, scores)
        }
        return noise_type, confidence, analysis

    def _get_noise_recommendations(self, noise_type, scores):
        recommendations = []
        if noise_type == 'additive':
            recommendations.append("检测到加性噪音（如风扇声、电流声）")
            recommendations.append("推荐处理方法：谱减法、维纳滤波、多频段降噪")
            recommendations.append("改善建议：检查电磁干扰、使用屏蔽线")
        else:
            recommendations.append("检测到乘性噪音（如回声、混响）")
            recommendations.append("推荐处理方法：同态滤波、反卷积、去混响")
            recommendations.append("改善建议：改善环境吸音、使用定向麦克风")
        return recommendations

    def separate_with_noise_awareness(self, audio, sample_rate, noise_type=None):
        if noise_type is None:
            noise_type, _, analysis = self.classify_noise_type(audio, sample_rate)
        else:
            analysis = None

        if np.max(np.abs(audio)) > 0:
            audio = audio / (np.max(np.abs(audio)) + 1e-8)

        nperseg = min(1024, len(audio) // 4)
        if nperseg < 128:
            nperseg = len(audio) // 2

        frequencies, times, stft_matrix = stft(audio, fs=sample_rate, nperseg=nperseg)
        magnitude = np.abs(stft_matrix)
        phase = np.angle(stft_matrix)

        frame_energy = np.sum(magnitude ** 2, axis=0)
        n_noise_frames = max(5, len(frame_energy) // 10)
        quietest_frames = np.argsort(frame_energy)[:n_noise_frames]
        noise_est = np.mean(magnitude[:, quietest_frames], axis=1, keepdims=True)

        if noise_type == 'additive':
            speech_magnitude = np.maximum(magnitude - 1.5 * noise_est, 0.02 * magnitude)
        else:
            snr = magnitude / (noise_est + 1e-8)
            adaptive_factor = 1 - np.exp(-snr / 10)
            speech_magnitude = np.maximum(magnitude - 1.2 * noise_est * adaptive_factor, 0.05 * magnitude)

        if speech_magnitude.shape[0] > 3 and speech_magnitude.shape[1] > 3:
            speech_magnitude = median_filter(speech_magnitude, size=(3, 3))

        speech_stft = speech_magnitude * np.exp(1j * phase)
        _, cow_sound = istft(speech_stft, fs=sample_rate)
        cow_sound = cow_sound[:len(audio)]
        noise = audio - cow_sound
        return cow_sound, noise, analysis

    def record_audio_simple(self, duration=10, sample_rate=16000, filename=None):
        print(f"\n准备录音，时长 {duration} 秒...")
        try:
            import pyaudio
            import wave
            CHUNK = 1024
            FORMAT = pyaudio.paInt16
            CHANNELS = 1
            p = pyaudio.PyAudio()
            stream = p.open(format=FORMAT, channels=CHANNELS, rate=sample_rate, input=True, frames_per_buffer=CHUNK)
            print("录音开始...")
            frames = []
            for i in range(0, int(sample_rate / CHUNK * duration)):
                data = stream.read(CHUNK)
                frames.append(data)
            stream.stop_stream()
            stream.close()
            p.terminate()
            audio_data = b''.join(frames)
            audio_int16 = np.frombuffer(audio_data, dtype=np.int16)
            audio = audio_int16.astype(np.float32) / 32767.0
            if filename:
                with wave.open(filename, 'wb') as wf:
                    wf.setnchannels(CHANNELS)
                    wf.setsampwidth(p.get_sample_size(FORMAT))
                    wf.setframerate(sample_rate)
                    wf.writeframes(audio_data)
            return audio, sample_rate
        except ImportError:
            print("\n未找到录音库，请使用外部软件录音")
            return None, None

    def extract_mfcc_simple(self, audio, sample_rate):
        frame_size = int(0.025 * sample_rate)
        hop_size = int(0.010 * sample_rate)
        n_frames = (len(audio) - frame_size) // hop_size + 1
        if n_frames <= 0:
            return None

        mfcc_features = []
        for i in range(min(n_frames, 100)):
            start = i * hop_size
            end = start + frame_size
            frame = audio[start:end] * np.hanning(frame_size)
            fft_vals = np.abs(np.fft.rfft(frame))[:len(fft_vals) // 2]
            if len(fft_vals) > 0:
                freqs = np.linspace(0, sample_rate / 2, len(fft_vals))
                spectral_centroid = np.sum(freqs * fft_vals) / (np.sum(fft_vals) + 1e-8)
                geometric_mean = np.exp(np.mean(np.log(fft_vals + 1e-8)))
                arithmetic_mean = np.mean(fft_vals)
                spectral_flatness = geometric_mean / (arithmetic_mean + 1e-8)
                mfcc_features.append({'spectral_centroid': spectral_centroid, 'spectral_flatness': spectral_flatness})

        if not mfcc_features:
            return None

        sc = [f['spectral_centroid'] for f in mfcc_features]
        sf = [f['spectral_flatness'] for f in mfcc_features]
        zcr = np.sum(np.abs(np.diff(np.sign(audio)))) / (2 * len(audio))

        rhythmic_strength = 1.0
        if len(audio) > sample_rate:
            autocorr = np.correlate(audio[:sample_rate], audio[:sample_rate], mode='full')[len(audio) // 2:]
            if len(autocorr) > 500:
                rhythmic_strength = np.max(autocorr[100:500]) / (np.mean(autocorr[100:500]) + 1e-8)

        return {
            'mfcc_mean': np.array([np.mean(sc), np.mean(sf)]),
            'timbre_mean': np.array([np.std(sc), np.std(sf)]),
            'zcr': zcr,
            'spectral_centroid': np.mean(sc),
            'spectral_flatness': np.mean(sf),
            'rhythmic_strength': rhythmic_strength,
            'duration': len(audio) / sample_rate,
            'rms': np.sqrt(np.mean(audio ** 2))
        }

    def identify_sound_type(self, features):
        if features is None or features['rms'] < 0.01:
            return 'unknown', 0, {}, {}

        scores = {}
        details = {}
        for sound_type, info in self.sound_database.items():
            score = 0
            det = {}
            template = info['features']['mfcc_mean_template']
            feat_vec = np.array([features['spectral_centroid'], features['spectral_flatness']])
            tmp_vec = np.array(template[:2])
            dist = euclidean(feat_vec, tmp_vec)
            sim = 1 / (1 + dist / 1000)
            score += sim * 0.4
            det['mfcc'] = sim

            zcr_min, zcr_max = info['features']['zcr_range']
            zcr_match = 1 if zcr_min <= features['zcr'] <= zcr_max else max(0, 1 - min(abs(features['zcr'] - zcr_min),
                                                                                       abs(features['zcr'] - zcr_max)) / 0.3)
            score += zcr_match * 0.2
            det['zcr'] = zcr_match

            sf_min, sf_max = info['features']['spectral_flatness']
            sf_match = 1 if sf_min <= features['spectral_flatness'] <= sf_max else max(0, 1 - min(
                abs(features['spectral_flatness'] - sf_min), abs(features['spectral_flatness'] - sf_max)) / 0.3)
            score += sf_match * 0.15
            det['sf'] = sf_match

            if sound_type == 'rumination':
                rh_match = 1 if features['rhythmic_strength'] > 2.5 else 0.5 if features[
                    'rhythmic_strength'] > 1.5 else 0
                score += rh_match * 0.15
            else:
                rh_match = 1 if features['rhythmic_strength'] < 2 else 0.5
                score += rh_match * 0.1
            det['rhythm'] = rh_match

            dur_min, dur_max = info['features']['expected_duration']
            dur_match = 1 if dur_min <= features['duration'] <= dur_max else 0
            score += dur_match * 0.1
            det['dur'] = dur_match

            scores[sound_type] = score
            details[sound_type] = det

        best = max(scores, key=scores.get)
        return best, min(scores[best], 1.0), scores, details

    def analyze_cow_behavior(self, audio, sample_rate, segment_duration=2.0):
        print(f"\n开始行为分析...")
        seg_samples = int(segment_duration * sample_rate)
        n_seg = len(audio) // seg_samples
        results = []
        for i in range(min(n_seg, 50)):
            seg = audio[i * seg_samples:(i + 1) * seg_samples]
            feat = self.extract_mfcc_simple(seg, sample_rate)
            if feat:
                typ, conf, _, _ = self.identify_sound_type(feat)
                if conf > 0.3 and typ != 'unknown':
                    results.append({
                        'seg': i + 1,
                        'start': i * segment_duration,
                        'end': (i + 1) * segment_duration,
                        'type': typ,
                        'name': self.sound_database[typ]['name'],
                        'conf': conf
                    })
        return results

    # ====================== 【新增：准确率评估模块】 ======================
    def evaluate_model(self, test_folder):
        """
        批量测试文件夹，计算：准确率、精确率、召回率、F1、混淆矩阵
        文件夹结构要求：
        test_folder/
            rumination/xxx.wav
            eating/xxx.wav
            mounting/xxx.wav
            normal_call/xxx.wav
            distress_call/xxx.wav
        """
        print("\n" + "=" * 60)
        print("开始模型准确率评估（批量测试）")
        print("=" * 60)

        if not os.path.exists(test_folder):
            print(f"错误：测试文件夹 {test_folder} 不存在！")
            return

        y_true = []
        y_pred = []
        file_results = []

        for label_name in self.sound_database.keys():
            folder = os.path.join(test_folder, label_name)
            if not os.path.exists(folder):
                continue

            files = [f for f in os.listdir(folder) if f.endswith('.wav')]
            print(f"\n正在测试类别：{self.sound_database[label_name]['name']} ({len(files)} 个文件)")

            for fname in files:
                path = os.path.join(folder, fname)
                try:
                    sr, audio = wavfile.read(path)
                    if len(audio.shape) > 1:
                        audio = np.mean(audio, axis=1)
                    audio = audio / (np.max(np.abs(audio)) + 1e-8)
                    cow, _, _ = self.separate_with_noise_awareness(audio, sr)
                    res = self.analyze_cow_behavior(cow, sr)
                    if not res:
                        pred = 'unknown'
                        conf = 0.0
                    else:
                        pred = max(res, key=lambda x: x['conf'])['type']
                        conf = max(res, key=lambda x: x['conf'])['conf']

                    y_true.append(label_name)
                    y_pred.append(pred)
                    file_results.append({
                        'file': fname,
                        'true': label_name,
                        'pred': pred,
                        'true_name': self.sound_database[label_name]['name'],
                        'pred_name': self.sound_database.get(pred, {}).get('name', '未知'),
                        'confidence': conf
                    })
                    print(f"  {fname} | 真实：{self.sound_database[label_name]['name']} | 识别：{self.sound_database.get(pred, {}).get('name', '未知')} ({conf:.1%})")
                except Exception as e:
                    print(f"  {fname} 读取失败：{e}")

        print("\n" + "=" * 60)
        print("模型评估结果")
        print("=" * 60)

        valid = [i for i, (p, t) in enumerate(zip(y_pred, y_true)) if p != 'unknown']
        yt_valid = [y_true[i] for i in valid]
        yp_valid = [y_pred[i] for i in valid]

        if len(yt_valid) == 0:
            print("无有效识别结果！")
            return

        acc = accuracy_score(yt_valid, yp_valid)
        print(f"\n✅ 总体准确率：{acc:.2%}")
        print(f"✅ 有效测试样本数：{len(yt_valid)}")
        print(f"✅ 无法识别样本数：{len(y_true) - len(yt_valid)}")

        print("\n📊 分类报告（精确率、召回率、F1）：")
        print(classification_report(
            yt_valid, yp_valid,
            target_names=[self.sound_database[k]['name'] for k in sorted(self.sound_database.keys())],
            digits=2
        ))

        print("\n📊 混淆矩阵：")
        cm = confusion_matrix(yt_valid, yp_valid)
        print(cm)

        with open('model_evaluation_report.txt', 'w', encoding='utf-8') as f:
            f.write("牛声识别模型评估报告\n")
            f.write("=" * 50 + "\n")
            f.write(f"总测试样本：{len(y_true)}\n")
            f.write(f"有效样本：{len(yt_valid)}\n")
            f.write(f"准确率：{acc:.2%}\n\n")
            f.write("逐文件结果：\n")
            for r in file_results:
                f.write(f"{r['file']} | 真实：{r['true_name']} | 识别：{r['pred_name']} ({r['confidence']:.1%})\n")
        print("\n评估报告已保存至：model_evaluation_report.txt")
        return acc

    def generate_behavior_report(self, results, total_duration):
        print("\n" + "=" * 70)
        print("牛行为分析报告")
        print("=" * 70)
        stats = defaultdict(lambda: {'count': 0, 'duration': 0})
        for r in results:
            t = r['type']
            stats[t]['count'] += 1
            stats[t]['duration'] += 2.0
        print(f"总时长：{total_duration:.1f}s  有效段：{len(results)}")
        for t, v in stats.items():
            print(f"  {self.sound_database[t]['name']}：{v['count']}次，{v['duration']:.1f}s")
        return stats

    def print_noise_analysis_report(self, analysis):
        print("\n" + "=" * 70)
        print("噪音分析报告")
        print("=" * 70)
        nt = '加性' if analysis['noise_type'] == 'additive' else '乘性'
        print(f"噪音类型：{nt}，置信度：{analysis['confidence']:.1%}")

    def save_audio(self, audio, fn, sr):
        audio = audio / (np.max(np.abs(audio)) + 1e-8)
        wavfile.write(fn, sr, (audio * 32767).astype(np.int16))
        print(f"已保存：{fn}")


def main():
    print("=" * 70)
    print("牛声音智能识别系统 v2.0 - 新增准确率评估")
    print("=" * 70)

    analyzer = CowSoundAnalyzer()

    print("\n请选择模式：")
    print("1. 分析单个音频文件")
    print("2. 录音分析")
    print("3. 【新增】批量测试模型（算准确率）")

    choice = input("\n选择(1/2/3)：").strip()

    if choice == '1':
        fn = input("输入WAV文件路径：").strip()
        if not os.path.exists(fn):
            print("文件不存在")
            return
        sr, audio = wavfile.read(fn)
        if len(audio.shape) > 1:
            audio = np.mean(audio, axis=1)
        audio = audio / (np.max(np.abs(audio)) + 1e-8)
        nt, _, na = analyzer.classify_noise_type(audio, sr)
        analyzer.print_noise_analysis_report(na)
        cow, noise, _ = analyzer.separate_with_noise_awareness(audio, sr, nt)
        analyzer.save_audio(cow, 'separated_cow.wav', sr)
        res = analyzer.analyze_cow_behavior(cow, sr)
        if res:
            analyzer.generate_behavior_report(res, len(cow) / sr)

    elif choice == '2':
        dur = float(input("录音时长(秒)：") or 5)
        audio, sr = analyzer.record_audio_simple(dur, 16000, 'record.wav')
        if audio is not None:
            nt, _, na = analyzer.classify_noise_type(audio, sr)
            analyzer.print_noise_analysis_report(na)
            cow, _, _ = analyzer.separate_with_noise_awareness(audio, sr)
            res = analyzer.analyze_cow_behavior(cow, sr)
            if res:
                analyzer.generate_behavior_report(res, len(cow) / sr)

    # ====================== 【新增：菜单3：一键算准确率】 ======================
    elif choice == '3':
        test_dir = input("请输入测试集文件夹路径：").strip()
        analyzer.evaluate_model(test_dir)

    print("\n完成！")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"错误：{e}")