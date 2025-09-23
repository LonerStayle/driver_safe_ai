import streamlit as st
import cv2, json, time, tempfile, requests
import numpy as np
import sounddevice as sd
import soundfile as sf
import websocket
from collections import deque
from ultralytics import YOLO
import mediapipe as mp
from pydub import AudioSegment
from pydub.playback import _play_with_simpleaudio

# streamlit run app/web.py

WS_URL  = "ws://localhost:8000/ws"
TTS_URL = "http://localhost:8000/tts"
STT_URL = "http://localhost:8000/stt"

# 3초 버퍼(예: 30fps 기준)
SEQ_LEN = 90  

# 모델/미디어파이프 초기화 (단순 버전)
yolo = YOLO("model/yolov11n-face.pt")
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=True,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5
)


# UI Init
st.set_page_config(page_title="졸음운전 탐지", layout="centered")
st.title("🚗 졸음운전 탐지 시스템")
run = st.checkbox("실행하기")
frame_view = st.image([])

if "start_time" not in st.session_state:
    st.session_state["start_time"] = None  
if "ws_connected" not in st.session_state:
    st.session_state["ws_connected"] = False

def record_audio(duration=5, sr=16000):
    st.info("🎤 기사님 답변을 말씀해주세요...")
    audio = sd.rec(int(duration * sr), samplerate=sr, channels=1, dtype="int16")
    sd.wait()
    tmpfile = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    sf.write(tmpfile.name, audio, sr)
    return tmpfile.name

def open_ws():
    ws = websocket.WebSocket()
    ws.connect(WS_URL)  # 간단 연결
    st.session_state["ws_connected"] = True
    return ws

def close_ws(ws):
    try:
        ws.close()
    except Exception:
        pass
    st.session_state["ws_connected"] = False

st.session_state["is_pred"] = False
if run:
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        st.error("카메라를 열 수 없습니다.")
        st.stop()

    ws = open_ws()
    buffer = deque(maxlen=SEQ_LEN)

    while run:
        ok, frame = cap.read()
        if not ok:
            st.warning("카메라 프레임을 읽을 수 없습니다.")
            break

        # 얼굴 검출 → 랜드마크 → keypoints 시퀀스 축적
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        det = yolo.predict(source=rgb, conf=0.5, verbose=False)
        faces = det[0].boxes.xyxy.cpu().numpy()

        if len(faces) > 0:
            x1, y1, x2, y2 = map(int, faces[0])
            face_img = rgb[y1:y2, x1:x2]
            res = face_mesh.process(face_img)

            if res.multi_face_landmarks:
                h, w, _ = face_img.shape
                pts = []
                for lm in res.multi_face_landmarks[0].landmark:
                    pts.extend([lm.x * w, lm.y * h])
                buffer.append(pts)

                # 시퀀스가 가득 차면 서버로 보냄
                if len(buffer) == buffer.maxlen and st.session_state["ws_connected"]:
                    try:
                        ws.send(json.dumps({"keypoints_seq": list(buffer)}))
                        resp = json.loads(ws.recv())
                    except Exception as e:
                        st.error(f"WebSocket 오류: {e}")
                        break

                    pred = int(resp["prediction"])
                    prob = float(resp["probability"])

                    # 화면에 표시
                    cv2.putText(frame, f"Drowsy={pred} p={prob:.2f}",
                                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1,
                                (0,0,255) if pred==1 else (0,255,0), 2)
                    cv2.rectangle(frame, (x1,y1), (x2,y2),
                                  (0,255,0), 2)

                    # === 핵심 전략: 3초 연속 1이면 개입 ===
                    if pred == 1:
                        if st.session_state["start_time"] is None:
                            st.session_state["start_time"] = time.time()
                        elapsed = time.time() - st.session_state["start_time"]
                        if elapsed >= 3.0 and st.session_state["is_pred"] == False:                            
                            st.session_state["is_pred"] == True

                            # 1) TTS 질문 받기 + 재생
                            response  = requests.post(TTS_URL, timeout=120)
                            if not response.ok:
                                st.error("TTS 요청 실패")
                                st.session_state["is_pred"] == False
                                st.session_state["start_time"] = None    
                                continue
                            
                            audio_file = "output.mp3"
                            with open(audio_file, "wb") as f:
                                f.write(response.content)
                            
                            sound = AudioSegment.from_file(audio_file, format="mp3")
                            play_obj = _play_with_simpleaudio(sound)
                            play_obj.wait_done()

                            # 2) 기사님 답변 녹음 → STT 업로드
                            wav_path = record_audio(duration=5)
                            with open(wav_path, "rb") as f:
                                r2 = requests.post(STT_URL, files={"file": f}, timeout=60)

                            if r2.ok:
                                d2 = r2.json()
                                st.info(f"🗣️ STT 결과: {d2.get('answer','')} (유효={d2.get('valid')})")
                            else:
                                st.error("STT 요청 실패")

                            # 3) 타이머 초기화 
                            st.session_state["is_pred"] == False
                            st.session_state["start_time"] = None
                    else:
                        st.session_state["start_time"] = None

        # 화면 갱신
        frame_view.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    # 종료 처리
    cap.release()
    close_ws(ws)