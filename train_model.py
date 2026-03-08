from ultralytics import YOLO
import sys

def main():
    print("Starting YOLOv8 training on Kvasir-SEG dataset...", flush=True)
    
    # Load a pretrained YOLOv8 nano model
    model = YOLO("yolov8n.pt")
    
    print("Pretrained model loaded successfully.", flush=True)
    try:
        # Try training with MPS for M-series macs
        results = model.train(
            data="data.yaml",
            epochs=20, # 20 epochs for quick retraining without overfitting
            imgsz=640,
            device="mps",
            patience=5, # Early stopping if no improvement
            batch=8
        )
    except Exception as e:
        print(f"MPS training failed ({e}), falling back to CPU...", flush=True)
        results = model.train(
            data="data.yaml",
            epochs=20,
            imgsz=640,
            device="cpu",
            patience=5,
            batch=8
        )
        
    print("Training complete! Model saved to runs/detect/train/weights/", flush=True)
    
if __name__ == '__main__':
    main()
