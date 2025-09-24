# fast_record.py
import io, time,  collections
import sounddevice as sd
import webrtcvad
import soundfile as sf
import numpy as np

def record_utterance_fast(
    sr: int = 16000,
    frame_ms: int = 30,        # webrtcvad 허용: 10/20/30
    pre_roll_ms: int = 200,    # 발화 직전 여유(앞부분 안잘리게)
    silence_ms: int = 250,     # 이만큼의 무성 구간이 오면 종료
    max_seconds: float = 3.0,  # 안전 제한(너무 길어지지 않게)
    vad_level: int = 2         # 0~3 (클수록 공격적)
) -> io.BytesIO:
    vad = webrtcvad.Vad(vad_level)
    frame_len = int(sr * frame_ms / 1000)        # 샘플 수
    silence_need = max(1, int(silence_ms / frame_ms))
    pre_frames = collections.deque(maxlen=max(1, int(pre_roll_ms / frame_ms)))

    started = False
    silence_cnt = 0
    frames = []

    def callback(indata, frames_count, time_info, status):
        nonlocal started, silence_cnt, frames
        pcm = bytes(indata)
        try:
            speech = vad.is_speech(pcm, sr) # True/False
        except Exception:
            speech = False

        if not started:
            pre_frames.append(pcm)          # 발화 전 프리롤 유지
            if speech:
                started = True
                frames.extend(pre_frames)   # 프리롤 포함하여 시작
        if started:
            frames.append(pcm)
            if speech:
                silence_cnt = 0
            else:
                silence_cnt += 1

    t0 = time.time()
    # RawInputStream: 변환 없이 int16 바로 받음 → 오버헤드 최소화
    with sd.RawInputStream(samplerate=sr, channels=1, dtype='int16',
                           blocksize=frame_len, callback=callback):
        while True:
            # 발화가 시작된 뒤 침묵이 충분히 쌓이면 종료
            if started and silence_cnt >= silence_need:
                break
            # 과도하게 길어지면 중단
            if time.time() - t0 > max_seconds:
                break
            # 너무 바쁘게 돌리지 않게 살짝 쉼
            time.sleep(frame_ms / 1000.0 / 2)

    audio_bytes = b''.join(frames if frames else list(pre_frames))
    audio_np = np.frombuffer(audio_bytes, dtype=np.int16)

    # 메모리 WAV로 래핑
    buf = io.BytesIO()
    # with wave.open(buf, 'wb') as wf:
    #     wf.setnchannels(1)
    #     wf.setsampwidth(2)      # int16 = 2바이트
    #     wf.setframerate(sr)
    #     wf.writeframes(audio_bytes)
    sf.write(buf, audio_np, sr, format="WAV", subtype="PCM_16")
    buf.seek(0)
    return buf
