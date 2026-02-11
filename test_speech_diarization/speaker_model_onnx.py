import numpy as np
import sherpa_onnx

class SpeakerModelOnnx:
    def __init__(self, model_path: str, sample_rate: int = 16000):
        self.sample_rate = sample_rate

        config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=model_path,
            num_threads=1,
            debug=False,
            provider="cpu",
        )
        self.extractor = sherpa_onnx.SpeakerEmbeddingExtractor(config)

    def extract_embedding(self, audio: np.ndarray) -> np.ndarray:
        # audio: 1D float32, 16kHz mono
        stream = self.extractor.create_stream()
        stream.accept_waveform(self.sample_rate, audio.astype(np.float32))
        stream.input_finished()
        emb = np.array(self.extractor.compute(stream), dtype=np.float32)
        # L2 norm
        norm = np.linalg.norm(emb)
        if norm > 1e-6:
            emb = emb / norm
        return emb

    @staticmethod
    def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-6))
