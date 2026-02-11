class Config:
    # 音频参数 (保持不变)
    SAMPLE_RATE = 16000
    FRAME_LENGTH_MS = 25
    FRAME_SHIFT_MS = 10
    FRAME_LENGTH = int(SAMPLE_RATE * FRAME_LENGTH_MS / 1000)
    FRAME_SHIFT = int(SAMPLE_RATE * FRAME_SHIFT_MS / 1000)
    
    # 窗口参数 - 改小！
    DECISION_WINDOW_SEC = 1.0  # 从 1.5 改成 1.0 秒
    DECISION_WINDOW_FRAMES = int(DECISION_WINDOW_SEC * 1000 / FRAME_SHIFT_MS)
    
    # L1: 物理特征阈值 - 调整！
    RMS_HIGH_THRESHOLD = 0.12  # 从 0.15 降到 0.12 (更敏感)
    RMS_LOW_THRESHOLD = 0.02   # 从 0.03 降到 0.02 (更敏感)
    SPECTRAL_CENTROID_THRESHOLD = 2000
    
    # L2: 声纹相似度阈值
    SIMILARITY_ME_THRESHOLD = 0.28
    SIMILARITY_OTHER_THRESHOLD = 0.10
    
    # L3: 时间平滑 - 减少窗口，加快反应
    SMOOTHING_WINDOW_SIZE = 3   # 从 5 改成 3
    SWITCH_THRESHOLD = 2        # 从 3 改成 2
    
    # 模型路径
    ECAPA_MODEL_PATH = "models/ecapa_voxceleb.pth"
    ENROLLMENT_PATH = "enrollment_embedding.npy"
