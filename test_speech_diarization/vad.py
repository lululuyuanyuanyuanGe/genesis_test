# vad.py (改进版 - 连续性判断 + 动态阈值)
import numpy as np
from collections import deque
from config import Config

class VAD:
    def __init__(self, aggressiveness=2):
        # 降低阈值，并加入连续性缓冲
        self.energy_threshold = 0.005  # 从 0.01 降到 0.005
        self.speech_buffer = deque(maxlen=3)  # 最近 3 帧
        
    def is_speech(self, frame):
        """
        基于RMS能量 + 连续性判断
        """
        rms = np.sqrt(np.mean(frame**2))
        
        # 加入缓冲，避免单帧噪声
        self.speech_buffer.append(rms > self.energy_threshold)
        
        # 只有最近 3 帧里有 2 帧以上是语音，才判定为语音
        speech_count = sum(self.speech_buffer)
        return speech_count >= 2
