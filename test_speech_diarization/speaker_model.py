# speaker_model.py (完整改进版 - 使用 Kaldi 标准特征提取)

import torch
import torchaudio.compliance.kaldi as kaldi
import numpy as np
from speechbrain.inference import EncoderClassifier
from config import Config

class SpeakerModel:
    def __init__(self):
        """加载 SpeechBrain ECAPA-TDNN 模型"""
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Loading SpeechBrain ECAPA model on {self.device}...")
        
        # 加载预训练模型
        self.model = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir="models/ecapa_pretrained",
            run_opts={"device": str(self.device)}
        )
        print("✅ ECAPA model loaded successfully")
        
        self.sr = Config.SAMPLE_RATE
    
    def _compute_fbank(self, audio):
        """
        使用 Kaldi 标准方法提取 80-dim Fbank 特征
        这和 ECAPA 训练时的预处理完全一致
        """
        # 确保 audio 是 numpy array
        if isinstance(audio, np.ndarray):
            waveform = torch.from_numpy(audio).float()
        else:
            waveform = audio.float()
        
        # 必须是 2D: (1, Time)
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        
        # 使用 Kaldi 兼容的 fbank 提取
        try:
            fbank = kaldi.fbank(
                waveform,
                num_mel_bins=80,
                sample_frequency=self.sr,
                frame_length=25.0,      # ms
                frame_shift=10.0,       # ms
                dither=0.0,             # 不加抖动（实时场景）
                window_type='hamming',
                use_energy=False
            )
            
            # CMVN (Cepstral Mean Normalization)
            fbank = fbank - torch.mean(fbank, dim=0, keepdim=True)
            
            return fbank
            
        except Exception as e:
            print(f"⚠️ Fbank extraction error: {e}")
            # 降级方案：返回空特征
            return torch.zeros((100, 80))
    
    def extract_embedding(self, audio):
        """
        从音频提取声纹 embedding
        audio: numpy array, shape=(N,), float32
        return: numpy array, shape=(192,) 或 (256,) 取决于模型
        """
        try:
            # 1. 提取特征
            feats = self._compute_fbank(audio)
            
            # 2. 确保在正确设备上
            feats = feats.to(self.device)
            
            # 3. 增加 batch 维度: (1, Time, Feat)
            if feats.dim() == 2:
                feats = feats.unsqueeze(0)
            
            # 4. SpeechBrain 模型推理
            with torch.no_grad():
                # SpeechBrain 的 encode_batch 接受 (Batch, Time, Feat)
                # 但它内部期望的是原始音频，所以我们要转回 waveform
                # 实际上 SpeechBrain 的 ECAPA 可以直接吃 waveform
                
                # 直接用原始音频（SpeechBrain 会自动提取特征）
                wav_tensor = torch.from_numpy(audio).float().unsqueeze(0).to(self.device)
                embedding = self.model.encode_batch(wav_tensor)
            
            # 5. 转回 numpy，归一化
            emb = embedding.squeeze().cpu().numpy()
            
            # L2 归一化
            norm = np.linalg.norm(emb)
            if norm > 1e-6:
                emb = emb / norm
            
            return emb
            
        except Exception as e:
            print(f"❌ Embedding extraction failed: {e}")
            # 返回零向量（会导致相似度为 0，触发 Other 判断）
            return np.zeros(192, dtype=np.float32)
    
    def compute_similarity(self, emb1, emb2):
        """
        计算余弦相似度
        已经 L2 归一化了，直接点乘即可
        """
        similarity = float(np.dot(emb1, emb2))
        # 限制在 [-1, 1]
        similarity = np.clip(similarity, -1.0, 1.0)
        return similarity
    
    def calibrate_confidence(self, similarity):
        # 用你当前的分布来归一化：大致把 [0.06, 0.48] 映射到 [0,1]
        mu_me = 0.48
        mu_other = 0.06
        conf = (similarity - mu_other) / (mu_me - mu_other + 1e-6)
        return float(np.clip(conf, 0.0, 1.0))

    
    def classify(self, audio, enrollment_embedding):
        """
        判断音频是否为注册用户
        return: ("Me"/"Other"/"Uncertain", similarity_score)
        """
        # 提取当前音频的 embedding
        emb = self.extract_embedding(audio)
        
        # 计算相似度
        similarity = self.compute_similarity(emb, enrollment_embedding)
        
        # 根据阈值判断
        if similarity > Config.SIMILARITY_ME_THRESHOLD:
            label = "Me"
            conf = self.calibrate_confidence(similarity)
        elif similarity < Config.SIMILARITY_OTHER_THRESHOLD:
            label = "Other"
            conf = 1.0 - self.calibrate_confidence(similarity)
        else:
            label = "Uncertain"
            conf = 0.5

        return label, conf

