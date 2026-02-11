import numpy as np
from collections import deque
from config import Config
from audio_capture import AudioCapture
from vad import VAD
from physical_features import PhysicalFeatures
from speaker_model import SpeakerModel
from temporal_smoother import TemporalSmoother

class SpeakerPipeline:
    def __init__(self, enrollment_embedding):
        self.enrollment_emb = enrollment_embedding
        
        # 初始化各模块
        self.audio_capture = AudioCapture()
        self.vad = VAD()
        self.speaker_model = SpeakerModel()
        self.smoother = TemporalSmoother()
        
        # 音频缓冲 (用于累积到决策窗口长度)
        self.audio_buffer = deque(maxlen=int(Config.DECISION_WINDOW_SEC * Config.SAMPLE_RATE))
        self.frame_count = 0
        
    def process_frame(self, frame):
        """
        处理单帧音频
        return: dict {
            "speaker": "Me"/"Other"/"Unknown",
            "confidence": float,
            "method": "L1_Physical"/"L2_Voiceprint"/"L3_Smoothed"
        }
        """
        # 添加到缓冲
        self.audio_buffer.extend(frame)
        self.frame_count += 1
        
        # 每隔 N 帧做一次判断 (模拟 0.5 秒间隔)
        decision_interval_frames = int(0.3 * 1000 / Config.FRAME_SHIFT_MS)
        
        if self.frame_count % decision_interval_frames != 0:
            return None  # 还没到判断时刻
        
        # 取最近的决策窗口音频
        window_audio = np.array(list(self.audio_buffer))
        
        # VAD 判断
        if not self.vad.is_speech(frame):
            return {
                "speaker": "Silence",
                "confidence": 1.0,
                "method": "VAD"
            }
        
        # L1: 物理特征
        label_l1, conf_l1 = PhysicalFeatures.classify(window_audio)
        
        if label_l1 != "Uncertain":
            # L1 有明确判断,直接用
            final_label = self.smoother.update(label_l1)
            return {
                "speaker": final_label,
                "confidence": conf_l1,
                "method": "L1_Physical",
                "raw_l1": label_l1
            }
        
        # L2: 声纹模型
        label_l2, conf_l2 = self.speaker_model.classify(
            window_audio,
            self.enrollment_emb
        )
        
        # L3: 时间平滑
        final_label = self.smoother.update(label_l2)
        
        return {
            "speaker": final_label,
            "confidence": conf_l2,
            "method": "L2_Voiceprint",
            "raw_l1": label_l1,
            "raw_l2": label_l2,
            "similarity": conf_l2
        }
