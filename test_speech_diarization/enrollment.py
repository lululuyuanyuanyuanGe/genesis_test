# enrollment.py (改进版 - 多场景采样)

import sounddevice as sd
import numpy as np
from speaker_model import SpeakerModel
from vad import VAD
from config import Config

class Enrollment:
    def __init__(self):
        self.model = SpeakerModel()
        self.vad = VAD()
        self.sr = Config.SAMPLE_RATE
        
        # 三个场景的录音提示
        self.scenes = [
            {
                "name": "场景 1：安静环境",
                "prompt": "请在安静环境下自然说话 10 秒。\n可以介绍一下你今天在干什么，或者读一段你喜欢的文字。"
            },
            {
                "name": "场景 2：轻微噪声环境",
                "prompt": "请在有一点背景噪声的环境下说话 10 秒。\n（可以开着窗、放点音乐，模拟真实使用场景）"
            },
            {
                "name": "场景 3：改变位置/距离",
                "prompt": "请把手机放在你平时使用的位置（胸前/桌上），\n保持正常音量再说话 10 秒。"
            }
        ]
    
    def record_single_scene(self, scene_info, duration=10):
        """
        录制单个场景
        scene_info: dict with 'name' and 'prompt'
        return: audio array
        """
        print(f"\n{'='*60}")
        print(f"📍 {scene_info['name']}")
        print(f"{'='*60}")
        print(scene_info['prompt'])
        print(f"\n按 Enter 开始录制 {duration} 秒...")
        input()
        
        print("🎤 录制中，请开始说话...")
        audio = sd.rec(
            int(duration * self.sr),
            samplerate=self.sr,
            channels=1,
            dtype='float32'
        )
        sd.wait()
        print("✅ 录制完成\n")
        
        return audio.flatten()
    
    def validate_audio(self, audio):
        """
        简单质量检查：音量是否太小
        return: (is_valid, message)
        """
        rms = np.sqrt(np.mean(audio**2))
        
        if rms < 0.005:
            return False, "⚠️  音量太小，请重新录制（离麦克风近一点或说话声音大一点）"
        elif rms > 0.5:
            return False, "⚠️  音量过载/失真，请重新录制（离麦克风远一点或降低音量）"
        else:
            return True, f"✅ 音质合格 (RMS: {rms:.3f})"
    
    def extract_speech_segments(self, audio, min_duration=1.5):
        """
        用 VAD 从录音中提取有效语音段
        min_duration: 最小段长度（秒）
        return: list of audio segments
        """
        # 简单基于能量的 VAD 切分
        frame_ms = 30
        frame_len = int(self.sr * frame_ms / 1000)
        n_frames = len(audio) // frame_len
        
        speech_flags = []
        for i in range(n_frames):
            frame = audio[i*frame_len:(i+1)*frame_len]
            is_speech = self.vad.is_speech(frame)
            speech_flags.append(is_speech)
        
        # 合并连续语音帧
        segments = []
        in_segment = False
        start_idx = 0
        
        for i, is_speech in enumerate(speech_flags):
            if is_speech and not in_segment:
                in_segment = True
                start_idx = i * frame_len
            elif not is_speech and in_segment:
                end_idx = i * frame_len
                duration = (end_idx - start_idx) / self.sr
                if duration >= min_duration:
                    segments.append(audio[start_idx:end_idx])
                in_segment = False
        
        # 处理最后一段
        if in_segment:
            end_idx = n_frames * frame_len
            duration = (end_idx - start_idx) / self.sr
            if duration >= min_duration:
                segments.append(audio[start_idx:end_idx])
        
        return segments
    
    def record_multi_scene_enrollment(self):
        """
        三场景录音主流程
        return: 所有有效语音段的 embeddings 列表
        """
        all_embeddings = []
        
        print("\n" + "="*60)
        print("🎯 多场景声纹注册")
        print("="*60)
        print("我们将录制 3 段各 10 秒的音频，覆盖不同使用场景。")
        print("这样可以让声纹识别在各种环境下都更准确。\n")
        
        for i, scene in enumerate(self.scenes, 1):
            while True:
                # 录制
                audio = self.record_single_scene(scene, duration=10)
                
                # 质量检查
                is_valid, msg = self.validate_audio(audio)
                print(msg)
                
                if is_valid:
                    break
                else:
                    retry = input("是否重新录制这一段? (y/n): ")
                    if retry.lower() != 'y':
                        print("跳过此段（不推荐，会影响准确率）")
                        break
            
            # 提取语音段
            segments = self.extract_speech_segments(audio, min_duration=1.5)
            print(f"从这段录音中提取到 {len(segments)} 个有效语音段")
            
            # 对每个语音段提取 embedding
            for seg in segments:
                emb = self.model.extract_embedding(seg)
                all_embeddings.append(emb)
        
        return all_embeddings
    
    def create_enrollment_embedding(self, embeddings_list):
        """
        对多个 embeddings 求平均，得到最终的用户声纹
        """
        if len(embeddings_list) == 0:
            raise ValueError("没有有效的 embedding，注册失败")
        
        # 平均
        E_me = np.mean(embeddings_list, axis=0)
        
        # L2 归一化
        norm = np.linalg.norm(E_me)
        if norm > 1e-6:
            E_me = E_me / norm
        
        print(f"\n✅ 成功提取 {len(embeddings_list)} 个 embeddings 并平均")
        print(f"   最终 embedding norm: {np.linalg.norm(E_me):.3f}")
        
        return E_me
    
    def save_enrollment(self, embedding, path=Config.ENROLLMENT_PATH):
        """保存注册声纹"""
        np.save(path, embedding)
        print(f"💾 注册声纹已保存到: {path}\n")
    
    def load_enrollment(self, path=Config.ENROLLMENT_PATH):
        """加载注册声纹"""
        emb = np.load(path)
        print(f"📂 已加载注册声纹: {path}")
        return emb
    
    def run_enrollment(self):
        """
        完整注册流程（供 test_realtime.py 调用）
        """
        embeddings = self.record_multi_scene_enrollment()
        E_me = self.create_enrollment_embedding(embeddings)
        self.save_enrollment(E_me)
        return E_me
