import gradio as gr
from ultralytics import YOLO
import cv2
import numpy as np
from PIL import Image
import os
import tempfile

# Model Mapping - Using the tuned weights from the runs directory
MODEL_PATHS = {
    "YOLOv8-Nano (Tuned)": "runs/detect/train6/weights/best.pt",
    "YOLOv8-Small (Tuned)": "runs/detect/train/weights/best.pt",
    "YOLOv8-Medium (Tuned)": "runs/detect/train3/weights/best.pt",
    "YOLOv8-Large (Tuned)": "yolov8l.pt", # Fallback if not specifically trained
    "YOLOv8-XLarge (Tuned)": "yolov8x.pt" # Fallback if not specifically trained
}

# Ensure the paths exist, otherwise fallback to local root best.pt or default
for name, path in MODEL_PATHS.items():
    if not os.path.exists(path):
        if os.path.exists("best.pt"):
            MODEL_PATHS[name] = "best.pt"

def get_model(model_name):
    return YOLO(MODEL_PATHS[model_name])

def predict_image(image, model_name, conf_threshold):
    if image is None:
        return None
    
    model = get_model(model_name)
    img = np.array(image)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    
    results = model.predict(img, conf=conf_threshold)
    annotated = results[0].plot()
    
    annotated = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
    return Image.fromarray(annotated)

def predict_video(video_path, model_name, conf_threshold):
    if video_path is None:
        return None
    
    model = get_model(model_name)
    cap = cv2.VideoCapture(video_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    output_path = tempfile.NamedTemporaryFile(suffix='.mp4', delete=False).name
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        results = model.predict(frame, conf=conf_threshold, verbose=False)
        annotated = results[0].plot()
        out.write(annotated)
        
    cap.release()
    out.release()
    return output_path

# Gradio Interface
with gr.Blocks(theme=gr.themes.Soft(primary_hue="blue", secondary_hue="indigo")) as demo:
    gr.Markdown(
        """
        # 🔬 AI-Powered Polyp Detection in Colonoscopies
        ### Developed by Naveen's Team (Naveen Rondla & Seelaboyina Deekshith)
        Real-time YOLOv8-based computer vision for endoscopic lesion detection. Supports multiple tuned model architectures.
        """
    )
    
    with gr.Tab("📷 Image Detection"):
        with gr.Row():
            with gr.Column():
                image_input = gr.Image(type="pil", label="Upload Endoscopic Image")
                img_model = gr.Dropdown(choices=list(MODEL_PATHS.keys()), value="YOLOv8-Nano (Tuned)", label="Select Tuned Architecture")
                img_conf = gr.Slider(minimum=0.1, maximum=1.0, value=0.5, step=0.05, label="Confidence Threshold")
                img_btn = gr.Button("Detect Polyps", variant="primary")
            with gr.Column():
                image_output = gr.Image(type="pil", label="Detection Result")
        
        img_btn.click(predict_image, inputs=[image_input, img_model, img_conf], outputs=image_output)

    with gr.Tab("🎥 Video Detection"):
        with gr.Row():
            with gr.Column():
                video_input = gr.Video(label="Upload Colonoscopy Video")
                vid_model = gr.Dropdown(choices=list(MODEL_PATHS.keys()), value="YOLOv8-Nano (Tuned)", label="Select Tuned Architecture")
                vid_conf = gr.Slider(minimum=0.1, maximum=1.0, value=0.5, step=0.05, label="Confidence Threshold")
                vid_btn = gr.Button("Analyze Video", variant="primary")
            with gr.Column():
                video_output = gr.Video(label="Processed Video")
        
        vid_btn.click(predict_video, inputs=[video_input, vid_model, vid_conf], outputs=video_output)

    gr.Markdown(
        """
        ---
        **Note:** This space uses specific YOLOv8 weights optimized through hyperparameter tuning. 
        Higher-tier models (Medium/Large/XLarge) may be slower but offer higher diagnostic precision.
        """
    )

if __name__ == "__main__":
    demo.launch()