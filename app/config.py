# app/config.py
import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

BEST_THRESH = 0.7
FRAME_WINDOW = 90  # 3초 기준 (30fps 가정)

# 모델 경로
LSTM_MODEL_PATH = r"model\model_f8855.pth"

# Hugging Face 모델들
LLM_MODEL = "EleutherAI/polyglot-ko-1.3b"
TTS_MODEL = "tensorspeech/tts-fastspeech2-kss-ko"
STT_MODEL = "openai/whisper-small"