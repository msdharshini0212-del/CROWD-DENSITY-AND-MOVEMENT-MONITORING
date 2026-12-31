import cv2
import torch
import torchvision

# ---------------- MODEL ----------------
model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights="DEFAULT")
model.eval()

# ---------------- CAMERA ----------------
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

# ---------------- LOOP ----------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Preprocess
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = torch.tensor(img).permute(2,0,1).float()/255
    img = img.unsqueeze(0)

    # Prediction
    with torch.no_grad():
        outputs = model(img)

    count = 0

    boxes = outputs[0]['boxes']
    scores = outputs[0]['scores']
    labels = outputs[0]['labels']

    for i in range(len(boxes)):
        if labels[i] == 1 and scores[i] > 0.6:

            # ✅ FIX: convert tensor → numpy → int
            x1, y1, x2, y2 = boxes[i].cpu().numpy().astype(int)

            count += 1

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)

            cv2.putText(frame, f"{scores[i]:.2f}", (x1, y1-5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)

    # Display count
    cv2.putText(frame, f"People Count: {count}", (30,50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,0), 2)

    cv2.imshow("Faster R-CNN Counting", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()