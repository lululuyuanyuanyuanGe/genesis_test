import sounddevice as sd
import numpy as np
from collections import deque
from config import Config

class AudioCapture:
    def __init__(self):
        self.sr = Config.SAMPLE_RATE
        self.frame_length = Config.FRAME_LENGTH
        self.frame_shift = Config.FRAME_SHIFT
        self.buffer = deque(maxlen=self.frame_length)
        
    def callback(self, indata, frames, time, status):
        """实时音频回调"""
        if status:
            print(f"Audio callback status: {status}")
        # indata shape: (frames, channels)
        audio = indata[:, 0]  # 取单声道
        self.buffer.extend(audio)
    
    def get_frame(self):
        """获取一帧音频 (滑动窗口)"""
        if len(self.buffer) >= self.frame_length:
            frame = np.array(list(self.buffer)[:self.frame_length])
            # 移除旧样本
            for _ in range(self.frame_shift):
                self.buffer.popleft()
            return frame
        return None
    
    def start_stream(self):
        """启动音频流"""
        self.stream = sd.InputStream(
            samplerate=self.sr,
            channels=1,
            callback=self.callback,
            blocksize=self.frame_shift
        )
        self.stream.start()
        print(f"Audio stream started: {self.sr}Hz")
    
    def stop_stream(self):
        self.stream.stop()
        self.stream.close()
