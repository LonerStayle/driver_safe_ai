from fastapi import FastAPI, WebSocket
from pre_processing import extract_features
import numpy as np
import torch
from LSTMDrowsy import LSTMDrowsy
from typing import List
from pydantic import BaseModel


OPENPOSE_70_IDX = [
    # Jawline (0~16)
    10,  338,  297,  332,  284,  251,  389,  356,  454,
    323,  361,  288,  397,  365,  379,  378,  400,

    # Eyebrows (17~26)
    55,  107,  66,  105,  63,   
    285, 336, 296, 334, 293,   

    # Nose (27~35)
    1,  2,  98,  327,  168,  197,  195,  5,  4,

    # Eyes (36~41 left, 42~47 right)
    33, 160, 158, 133, 153, 144,   
    362, 385, 387, 263, 373, 380, 

    # Mouth (48~67)
    61,  146,  91,  181,  84,  17, 314, 405, 321, 375,
    291, 308, 324, 318, 402, 317, 14,  87,  178, 88,

    # Pupils (68,69)
    468, 473
]

def select_keypoints_70(flat_keypoints):
    """
    flat_keypoints: [x1,y1,x2,y2,...] (468개 * 2 = 936 길이)
    return: [x1,y1,x2,y2,...] (70개 * 2 = 140 길이)
    """
    coords = [(flat_keypoints[2*i], flat_keypoints[2*i+1]) for i in range(len(flat_keypoints)//2)]
    coords70 = [coords[idx] for idx in OPENPOSE_70_IDX]
    # 다시 flat하게 [x1,y1,...]로 변환
    flat70 = [v for xy in coords70 for v in xy]
    return flat70

app = FastAPI()

class KeypointsData(BaseModel):
    keypoints_seq: List[List[float]]   # [x1,y1,x2,y2,...]

model = None
device = "cuda" if torch.cuda.is_available() else "cpu"
BEST_THRESH = 0.7

# uvicorn fast_api:app --host 0.0.0.0 --port 8000
@app.on_event("startup")
async def load_model():
    global model
    model = LSTMDrowsy().to(device)
    model.load_state_dict(torch.load("model_f8855.pth", map_location=device))
    model.eval()



@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    while True:
        data = await ws.receive_json()  # {"keypoints_seq": [[...],[...],...]}
        keypoints_seq = data["keypoints_seq"]

        feature_seq = []
        for frame_kps in keypoints_seq:
            kp70 = select_keypoints_70(frame_kps)
            row = {"keypoints": kp70}
            features = extract_features(row)
            feature_seq.append(list(features.values()))

        X = np.array(feature_seq, dtype=np.float32).reshape(1, -1, 5)
        X = torch.tensor(X).to(device)

        with torch.no_grad():
            logits = model(X)
            probs = torch.softmax(logits, dim=1)[0, 1].item()

        pred = 1 if probs > BEST_THRESH else 0
        await ws.send_json({"probability": probs, "prediction": pred})