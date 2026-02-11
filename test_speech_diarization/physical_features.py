# physical_features.py (改进版 - 更保守的阈值)
import numpy as np
import librosa
from config import Config

class PhysicalFeatures:
    @staticmethod
    def compute_rms(frame):
        return np.sqrt(np.mean(frame ** 2))
    
    @staticmethod
    def compute_spectral_centroid(frame, sr=Config.SAMPLE_RATE):
        centroid = librosa.feature.spectral_centroid(
            y=frame, sr=sr, n_fft=512, hop_length=256
        )
        return np.mean(centroid)
    
    @staticmethod
    def classify(frame):
        """
        改进：只在非常明确的情况下给出判断，其他交给 L2
        """
        rms = PhysicalFeatures.compute_rms(frame)
        
        # 只有极端音量才直接判断
        if rms > 0.20:  # 非常大声 → 肯定是 Me (近场)
            return "Me", 0.95
        elif rms < 0.015:  # 非常小声 → 很可能是 Other 或静音
            return "Other", 0.85
        
        # 中间音量区间 → 看频谱
        try:
            centroid = PhysicalFeatures.compute_spectral_centroid(frame)
            
            # 只有频谱特征非常明显时才判断
            if centroid < 1500 and rms > 0.08:  # 低频且音量中等 → Me
                return "Me", 0.7
            elif centroid > 3000 and rms < 0.05:  # 高频且音量小 → Other
                return "Other", 0.7
        except:
            pass
        
        # 其他情况全部返回 Uncertain，交给 L2 声纹判断
        return "Uncertain", 0.0
