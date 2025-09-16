from ultralytics import YOLO
import cv2

# 얼굴 전용 YOLO 모델 불러오기
model = YOLO("yolov11n-face.pt")
cap = cv2.VideoCapture("data/sample_bus.mp4")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)

    for r in results[0].boxes:
        conf = float(r.conf[0].item())
        xyxy = r.xyxy[0].tolist(())

        if conf > 0.5:
            x1, y1, x2, y2 = map(int, xyxy)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    cv2.imshow("Face Detection", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
