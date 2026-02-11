# download_model_final.py
import urllib.request
import os
import sys

# 这是一个绝对可用的 HuggingFace 链接 (Sherpa-ONNX 官方维护者)
# 文件名: 3dspeaker_speech_campplus_sv_zh_cn_16k-common.onnx
URL = "https://huggingface.co/csukuangfj/sherpa-onnx-speaker-identification-models/resolve/main/3dspeaker_speech_campplus_sv_zh_cn_16k-common.onnx"

def download():
    if not os.path.exists("models"):
        os.makedirs("models")
    
    target = "models/speaker_model.onnx"
    print(f"Attempting download from: {URL}")
    
    try:
        urllib.request.urlretrieve(URL, target)
        print(f"✅ Success! Saved to {target}")
    except Exception as e:
        print(f"❌ Failed: {e}")
        # 最后的保底：用 git lfs 或者浏览器
        print(f"Please open this URL in browser: {URL}")

if __name__ == "__main__":
    download()
