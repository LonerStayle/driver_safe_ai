from fastapi import FastAPI, WebSocket, UploadFile, File
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse
from collections import deque
import os, shutil

from app.model_infer import predict_drowsy   
from app.odd_intervention import generate_question, speak_tts, listen_stt
from app.config import FRAME_WINDOW          
from fastapi.responses import StreamingResponse
import io
from tempfile import NamedTemporaryFile

# uvicorn app.fast_api:app --host 0.0.0.0 --port 8000
app = FastAPI()

# 정적파일(TTS wav 등) 제공
STATIC_DIR = "static"
os.makedirs(STATIC_DIR, exist_ok=True)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# 최근 프레임(필요시) — 여기선 딱히 안 씀
pred_buffer = deque(maxlen=FRAME_WINDOW)

# 1) WebSocket: 프론트가 keypoints_seq를 보내면 prob/pred를 돌려준다.
@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    try:
        while True:
            data = await ws.receive_json()  # 항상 먼저 받기
            seq = data.get("keypoints_seq", [])
            prob, pred = predict_drowsy(seq)  # 사용자 함수
            await ws.send_json({
                "probability": float(prob),
                "prediction": int(pred)
            })
    except Exception:
        # 클라이언트가 끊으면 여기로 옴
        pass

# 2) TTS: 질문을 만들고 음성 파일 경로를 돌려준다.
@app.post("/tts")
def tts_by_llm():
    question = generate_question()     # 사용자 함수
    print(question)
    audio = speak_tts(question)         
    return StreamingResponse(io.BytesIO(audio), media_type="audio/mpeg")

# 3) STT: 기사님 답변 업로드 받아서 텍스트로 바꾸고, 유효 여부 반환
# @app.post("/stt")
# async def stt_to_llm(file: UploadFile = File(...)):
#     tmp = os.path.join(STATIC_DIR, "driver_answer.wav")
#     with open(tmp, "wb") as f:
#         f.write(await file.read())

#     answer = listen_stt(tmp)               # 사용자 함수
#     valid = bool(answer and answer.strip())  # 비어있지 않으면 True

#     return {"answer": answer, "valid": valid}

@app.post("/stt")
async def stt_to_llm(file: UploadFile):
    # 업로드된 파일을 임시 WAV 파일로 저장
    with NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name
    
    # 원래 함수 그대로 호출
    text = listen_stt(tmp_path)
    return {"answer": text}