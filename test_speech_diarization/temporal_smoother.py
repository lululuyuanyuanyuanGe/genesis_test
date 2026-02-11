# temporal_smoother.py (改进版 - 更灵活的状态切换)
from collections import deque
from config import Config

class TemporalSmoother:
    def __init__(self):
        self.buffer = deque(maxlen=Config.SMOOTHING_WINDOW_SIZE)
        self.current_state = "Unknown"
        self.threshold = Config.SWITCH_THRESHOLD
        self.silence_count = 0  # 新增：连续静音计数
    
    def update(self, raw_label):
        self.buffer.append(raw_label)
        
        # 统计
        me_count = self.buffer.count("Me")
        other_count = self.buffer.count("Other")
        silence_count = self.buffer.count("Silence")
        
        # 如果连续静音，快速切换到 Silence
        if raw_label == "Silence":
            self.silence_count += 1
            if self.silence_count >= 2:  # 连续 2 次静音就切
                self.current_state = "Silence"
                return self.current_state
        else:
            self.silence_count = 0
        
        # 从 Silence 恢复到说话状态要快一点
        if self.current_state == "Silence":
            if me_count >= 1 or other_count >= 1:
                # 只要有 1 次判定为 Me/Other，立即切换
                self.current_state = "Me" if me_count > other_count else "Other"
                return self.current_state
        
        # 正常的状态切换逻辑
        if self.current_state == "Me":
            if other_count >= self.threshold:
                self.current_state = "Other"
        elif self.current_state == "Other":
            if me_count >= self.threshold:
                self.current_state = "Me"
        else:  # Unknown
            if me_count >= self.threshold:
                self.current_state = "Me"
            elif other_count >= self.threshold:
                self.current_state = "Other"
        
        return self.current_state
