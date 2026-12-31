from flask import Flask, Response, render_template
import cv2
from ultralytics import YOLO
import torch
import time

app = Flask(__name__)

# ---------------- LOAD MODEL ----------------
model = YOLO("yolov8n.pt")   # lightweight & fast
device = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------- CAMERA ----------------
cap = cv2.VideoCapture(0)

# Optional: reduce resolution for better FPS
cap.set(3, 640)
cap.set(4, 480)

# ---------------- FRAME GENERATOR ----------------
def generate_frames():
    prev_time = 0

    while True:
        success, frame = cap.read()
        if not success:
            break

        # YOLO inference
        results = model(frame, conf=0.5, imgsz=640, device=device, verbose=False)

        count = 0

        if results[0].boxes is not None:
            for box in results[0].boxes:
                cls_id = int(box.cls[0])

                if cls_id != 0:   # 0 = person
                    continue

                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                count += 1

                # Draw bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                # Confidence
                conf = float(box.conf[0])
                cv2.putText(frame, f"{conf:.2f}", (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)

        # ---------------- FPS ----------------
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if prev_time != 0 else 0
        prev_time = curr_time

        # Display info
        cv2.putText(frame, f"People: {count}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

        cv2.putText(frame, f"FPS: {int(fps)}", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

        # Convert frame for web
        _, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')


# ---------------- ROUTES ----------------
@app.route('/')
def index():
    return render_template('index.html')


@app.route('/video')
def video():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


# ---------------- RUN ----------------
if __name__ == "__main__":
    app.run(debug=True)