import sherpa_onnx
import soundfile as sf
import numpy as np

# 1. 配置模型
config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
    model="./3dspeaker_speech_eres2net_sv_en_voxceleb_16k.onnx",
    num_threads=1,
    debug=False,
    provider="cpu" 
)

# 2. 创建提取器
extractor = sherpa_onnx.SpeakerEmbeddingExtractor(config)

# 3. 加载音频 (必须是 16k)
# 用 soundfile 读取，audio 是 float32 数组
audio, sample_rate = sf.read("test_audio.wav")
if sample_rate != 16000:
    print("Error: Sample rate must be 16000")
    exit()

# 4. 创建流并计算 Embedding
stream = extractor.create_stream()
stream.accept_waveform(sample_rate, audio)
stream.input_finished()

embedding = extractor.compute(stream)
# embedding 就是一个 numpy list，可以直接拿来算余弦相似度
print(f"Embedding shape: {len(embedding)}") 
# 通常是 192 维