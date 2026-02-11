import time
import numpy as np
from enrollment import Enrollment
from pipeline import SpeakerPipeline
from audio_capture import AudioCapture

# test_realtime.py 里的 main() 函数

def main():
    print("=== Liaison Speaker Recognition Test ===\n")
    
    # Step 1: 注册用户声纹
    print("Step 1: 用户声纹注册")
    enroll = Enrollment()
    
    choice = input("是否重新录制注册音频? (y/n): ")
    if choice.lower() == 'y':
        # 使用新的多场景注册流程
        emb = enroll.run_enrollment()
    else:
        try:
            emb = enroll.load_enrollment()
        except:
            print("未找到注册文件，开始录制...")
            emb = enroll.run_enrollment()
    
    # Step 2: 启动实时识别
    print("\nStep 2: 启动实时说话人识别")
    print("开始说话测试...\n")
    
    pipeline = SpeakerPipeline(emb)
    audio_cap = AudioCapture()
    audio_cap.start_stream()
    
    try:
        while True:
            frame = audio_cap.get_frame()
            if frame is not None:
                result = pipeline.process_frame(frame)
                
                if result:
                    print(f"[{time.strftime('%H:%M:%S')}] "
                          f"Speaker: {result['speaker']:8s} | "
                          f"Conf: {result['confidence']:.3f} | "
                          f"Method: {result['method']}")
            
            time.sleep(0.01)
    
    except KeyboardInterrupt:
        print("\n停止测试")
        audio_cap.stop_stream()

if __name__ == "__main__":
    main()
