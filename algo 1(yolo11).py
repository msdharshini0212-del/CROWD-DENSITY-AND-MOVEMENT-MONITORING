import cv2
from ultralytics import YOLO
import torch

# ---------------- LOAD MODEL ----------------
model = YOLO("yolo11m.pt")

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

# ---------------- FIND EXTERNAL CAMERA ----------------
def find_camera():
    for i in range(5):  # check camera indexes 0–4
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if cap.isOpened():
            print(f"Camera found at index {i}")
            return cap
    return None

cap = find_camera()

if cap is None:
    print("No camera detected ❌")
    exit()

# ---------------- SET RESOLUTION ----------------
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

# ---------------- LOOP ----------------
while True:
    ret, frame = cap.read()
    if not ret:
        print("Frame not received ❌")
        break

    # YOLO inference
    results = model(frame, conf=0.5, device=device, verbose=False)

    count = 0

    for box in results[0].boxes:
        if int(box.cls[0]) != 0:   # person class
            continue

        # Convert coordinates safely
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)

        count += 1

        # Draw box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)

        # Confidence
        conf = float(box.conf[0])
        cv2.putText(frame, f"{conf:.2f}", (x1, y1-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)

    # Show count
    cv2.putText(frame, f"People Count: {count}", (30,50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,0), 2)

    cv2.imshow("YOLOv11 External Webcam", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()