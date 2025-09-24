import streamlit as st
import cv2, json, time, tempfile, requests
import numpy as np
import sounddevice as sd
import soundfile as sf
import websocket,io
from collections import deque
from ultralytics import YOLO
import mediapipe as mp
from fast_record import record_utterance_fast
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
status = st.empty() 

if "start_time" not in st.session_state:
    st.session_state["start_time"] = None  
if "ws_connected" not in st.session_state:
    st.session_state["ws_connected"] = False

def record_audio(duration=5, sr=16000):
    status.info("🎤 기사님 답변을 말씀해주세요...")  # ✅ UI 메시지는 그대로 유지
    audio = sd.rec(int(duration * sr), samplerate=sr, channels=1, dtype="float32")
    sd.wait()
    return audio, sr   # 파일 대신 (numpy 배열, 샘플레이트) 리턴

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

#  마이크 드라이버 워밍업을 해놓고 첫 단어 잘림과 같은 방지
with sd.RawInputStream(samplerate=16000, channels=1, dtype='int16', blocksize=480):
    time.sleep(0.05)   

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
                            st.session_state["is_pred"] = True
                            status.info("🎤 졸음이 판단되었습니다. 잠을 깨우기 위한 말을 걸 예정입니다.")
                            # 1) TTS 질문 받기 + 재생
                            response  = requests.post(TTS_URL, timeout=120)
                            if not response.ok:
                                status.error("TTS 요청 실패")
                                st.session_state["is_pred"] = False
                                st.session_state["start_time"] = None    
                                continue
                            
                            audio_file = "output.mp3"
                            with open(audio_file, "wb") as f:
                                f.write(response.content)
                            
                            
                            sound = AudioSegment.from_file(audio_file, format="mp3")
                            play_obj = _play_with_simpleaudio(sound)
                            play_obj.wait_done()

                            # audio_np, sr = record_audio(duration=1)
                            # status.info("📤 STT 서버로 전송 중...")
                        
                            # ✅ 파일 다시 읽어서 메모리 버퍼로 변환
                            # buf = io.BytesIO()
                            # sf.write(buf, audio_np, sr, format="WAV")
                            # buf.seek(0)

                            # r2 = requests.post(
                            #     STT_URL,
                            #     files={"file": ("audio.wav", buf, "audio/wav")},
                            #     timeout=60
                            # )

                            # 2) 기사님 답변 녹음 → STT 업로드
                        
                            # with open(wav_path, "rb") as f:
                            #     r2 = requests.post(STT_URL, files={"file": f}, timeout=60)
                            session = requests.Session()  # keep-alive로 미세 지연 줄이기

                            status = st.empty()
                            status.info("🎤 듣는 중...")  # UI 표시 (나중에 덮어쓰기/삭제 가능)

                            # ✅ 고정 1초 기다림 없이: 말 시작→말 끝(침묵) 즉시 종료
                            wav_buf = record_utterance_fast(
                                sr=16000,
                                frame_ms=30,
                                pre_roll_ms=150,
                                silence_ms=250,
                                max_seconds=2.5,
                                vad_level=2
                            )

                            wav_buf.seek(0)  # 꼭 필요!
                            status.info("📤 STT 전송 중...")
                            r2 = session.post(
                                STT_URL,
                                files={"file": ("mic.wav", wav_buf, "audio/wav")},  # mic.wav 확장자 꼭 필요
                                timeout=60
                            )

                            if r2.ok:
                                d2 = r2.json()
                                status.info(f"🗣️ STT 결과: {d2.get('answer','')} (대답이 완료되었습니다. 곧 다시 측정이 시작됩니다.))")
                            else:
                                status.error("STT 요청 실패")

                            # 3) 타이머 초기화
                            
                            # st.rerun()
                            st.session_state["is_pred"] = False
                            st.session_state["start_time"] = None
                            
                            time.sleep(3)
                            status.empty()
                        
                    else:
                        st.session_state["start_time"] = None

        # 화면 갱신
        frame_view.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    # 종료 처리
    cap.release()
    close_ws(ws)