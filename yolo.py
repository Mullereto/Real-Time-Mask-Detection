from ultralytics import YOLO
import cv2
import os

# Load YOLOv8 face model (download from yolov8-face repo)
model = YOLO("yolov12l-face.pt")  # use yolov12l-face.pt for better accuracy

# Read image
img_path = r"D:\project\Python\DL(Mostafa saad)\Project\Mask_detection\images\train\maksssksksss0.png"
img = cv2.imread(img_path)

# Run detection
results = model(img)

# Loop through detections
for r in results:
    for box in r.boxes:
        x1, y1, x2, y2 = box.xyxy[0].int().tolist()
        face = img[y1:y2, x1:x2]  # crop face

        # save cropped face
        os.makedirs("faces", exist_ok=True)
        cv2.imwrite(f"faces/face_{x1}_{y1}.jpg", face)

        # draw rectangle
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

cv2.imshow("Detected Faces", img)
cv2.waitKey(0)
cv2.destroyAllWindows()
