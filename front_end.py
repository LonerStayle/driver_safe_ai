import streamlit as st
import cv2
import mediapipe as mp
import requests
import numpy as np
from ultralytics import YOLO
from collections import deque
import websocket
import json


# WebSocket 주소
WS_URL = "ws://127.0.0.1:8000/ws"

# FastAPI 서버 주소
API_URL = "http://127.0.0.1:8000/predict"

# YOLO 모델 (사전학습 얼굴 검출용, yolov8n-face 같은 모델 필요)
yolo = YOLO("yolov11n-face.pt")

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode = True,
    max_num_faces = 1,
    refine_landmarks=True,
    min_detection_confidence = 0.5
)
# 프레임 버퍼 (90프레임)
buffer = deque(maxlen=90)

st.title("🚗 졸음운전 탐지 시스템")
run = st.checkbox("실행하기")

FRAME_WINDOW = st.image([])
cap = cv2.VideoCapture(0)

# WebSocket 연결
ws = websocket.WebSocket()
ws.connect(WS_URL)
while run:
    ret, frame = cap.read()
    if not ret:
        st.warning("카메라를 찾을 수 없습니다.")
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = yolo.predict(source=rgb, conf=0.5, verbose=False)
    faces = results[0].boxes.xyxy.cpu().numpy()

    if len(faces) > 0:
        x1, y1, x2, y2 = map(int, faces[0])
        face_crop = rgb[y1:y2, x1:x2]

        results_mp = face_mesh.process(face_crop)
        if results_mp.multi_face_landmarks:
            landmarks = results_mp.multi_face_landmarks[0]
            h, w, _ = face_crop.shape

            keypoints = []
            for lm in landmarks.landmark:
                x, y = lm.x * w, lm.y * h
                keypoints.extend([x, y])

            buffer.append(keypoints)

            if len(buffer) == buffer.maxlen:
                ws.send(json.dumps({"keypoints_seq": list(buffer)}))
                response = json.loads(ws.recv())
                cv2.putText(frame,
                            f"Drowsy={response['prediction']} (p={response['probability']:.2f})",
                            (10,30), cv2.FONT_HERSHEY_SIMPLEX, 1,
                            (0,0,255) if response["prediction"]==1 else (0,255,0), 2)

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)

    FRAME_WINDOW.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

cap.release()
ws.close()

