import cv2
from ultralytics import YOLO
import torch

# ---------------- FORCE GPU ----------------
if not torch.cuda.is_available():
    raise RuntimeError("❌ GPU not available. Install CUDA version of PyTorch.")

device = torch.device("cuda:0")
print("Using device:", device)
print("GPU:", torch.cuda.get_device_name(0))

# ---------------- LOAD MODEL ----------------
model = YOLO("yolov8m.pt")
model.to(device)

# ---------------- FIND CAMERA ----------------
def find_camera():
    for i in range(5):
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

cv2.namedWindow("YOLOv8 GPU People Detection", cv2.WINDOW_NORMAL)

# ---------------- LOOP ----------------
while True:
    ret, frame = cap.read()

    if not ret or frame is None:
        print("Frame not received ❌")
        continue

    # 🔥 FORCE GPU inference
    results = model(frame, conf=0.5, device=0, verbose=False)

    count = 0

    for box in results[0].boxes:
        if int(box.cls[0]) != 0:
            continue

        x1, y1, x2, y2 = map(int, box.xyxy[0])
        count += 1

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)

        conf = float(box.conf[0])
        cv2.putText(frame, f"{conf:.2f}", (x1, y1-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)

    cv2.putText(frame, f"People Count: {count}", (20,40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,0), 2)

    cv2.imshow("YOLOv8 GPU People Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()