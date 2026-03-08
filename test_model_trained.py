from ultralytics import YOLO
import cv2

try:
    print("Testing new generated last.pt on active image...")
    model = YOLO("runs/detect/train3/weights/last.pt")
    
    img = cv2.imread("Kvasir-SEG/cleaned_images/cju83yddek68q0850d2x7zfkm.jpg")
    results = model.predict(img, conf=0.01)
    
    print("Prediction results:", len(results[0].boxes))
    if len(results[0].boxes) > 0:
        print("Detected classes:", results[0].boxes.cls.tolist())
        print("Confidences:", results[0].boxes.conf.tolist())
    else:
        print("No detections made.")

except Exception as e:
    print("Error:", e)
