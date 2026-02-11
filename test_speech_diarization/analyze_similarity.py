import numpy as np
import sounddevice as sd
import matplotlib.pyplot as plt
import time

from speaker_model import SpeakerModel
from config import Config

SAMPLE_RATE = Config.SAMPLE_RATE

def record_segment(prompt, duration=20):
    print(f"\n=== {prompt} ===")
    input("按 Enter 开始录制...")
    print(f"录制 {duration} 秒... 请开始说话")
    audio = sd.rec(
        int(duration * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype='float32'
    )
    sd.wait()
    print("录制结束。")
    return audio.flatten()

def extract_similarities(audio, model, E_me, window_sec=1.5, hop_sec=0.5):
    win_len = int(window_sec * SAMPLE_RATE)
    hop_len = int(hop_sec * SAMPLE_RATE)
    sims = []
    for start in range(0, len(audio) - win_len, hop_len):
        seg = audio[start:start+win_len]
        emb = model.extract_embedding(seg)
        sim = model.compute_similarity(emb, E_me)
        sims.append(sim)
    return np.array(sims)

def main():
    # 1. 加载注册声纹
    try:
        E_me = np.load(Config.ENROLLMENT_PATH)
        print(f"Loaded enrollment embedding from {Config.ENROLLMENT_PATH}")
    except Exception as e:
        print("未找到注册声纹，请先跑一次 enrollment。")
        print(e)
        return

    # 2. 初始化模型
    model = SpeakerModel()

    # 3. 录制你自己 & 朋友
    my_audio = record_segment("第一段：只有你自己说话（建议 20 秒）", duration=20)
    friend_audio = record_segment("第二段：只让朋友说话（建议 20 秒）", duration=20)

    # 4. 计算相似度序列
    my_sims = extract_similarities(my_audio, model, E_me)
    other_sims = extract_similarities(friend_audio, model, E_me)

    # 5. 打印统计信息
    def stats(name, arr):
        print(f"\n{name} 相似度统计：")
        print(f"  count = {len(arr)}")
        print(f"  mean  = {arr.mean():.3f}")
        print(f"  std   = {arr.std():.3f}")
        print(f"  min   = {arr.min():.3f}")
        print(f"  25%   = {np.percentile(arr,25):.3f}")
        print(f"  50%   = {np.percentile(arr,50):.3f}")
        print(f"  75%   = {np.percentile(arr,75):.3f}")
        print(f"  max   = {arr.max():.3f}")

    stats("Me", my_sims)
    stats("Other", other_sims)

    # 6. 建议阈值（简单版：取两者中位数的中点）
    me_med = np.median(my_sims)
    other_med = np.median(other_sims)
    thr_me = (me_med + other_med) / 2.0
    thr_other = other_med  # 也可以再减一点 margin

    print(f"\n建议阈值（基于中位数）：")
    print(f"  SIMILARITY_ME_THRESHOLD     ≈ {thr_me:.3f}")
    print(f"  SIMILARITY_OTHER_THRESHOLD  ≈ {other_med:.3f}")

    # 7. 画直方图
    plt.figure(figsize=(8,5))
    plt.hist(my_sims, bins=20, alpha=0.6, label="Me", color="blue")
    plt.hist(other_sims, bins=20, alpha=0.6, label="Other", color="red")
    plt.axvline(me_med, color='blue', linestyle='--', label=f"Me median {me_med:.2f}")
    plt.axvline(other_med, color='red', linestyle='--', label=f"Other median {other_med:.2f}")
    plt.title("Similarity to E_me")
    plt.xlabel("Cosine similarity")
    plt.ylabel("Count")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
