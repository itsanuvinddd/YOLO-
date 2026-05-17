from ultralytics import YOLO
import cv2

# Load your trained model
model = YOLO("best.pt")

# Open webcam (0 = laptop cam, or use CCTV IP later)
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run detection
    results = model(frame, conf=0.4)

    # Show detections
    annotated_frame = results[0].plot()
    cv2.imshow("Wildlife Detection System", annotated_frame)

    # Exit key
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()