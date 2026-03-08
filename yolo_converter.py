import cv2
import os
import numpy as np

# Folder paths - Mawa, okasari ne folder names check chesko
image_dir = 'kvasir-seg/images'
mask_dir = 'kvasir-seg/masks'
output_img_dir = 'kvasir-seg/cleaned_images'
output_label_dir = 'kvasir-seg/labels'

os.makedirs(output_img_dir, exist_ok=True)
os.makedirs(output_label_dir, exist_ok=True)

# Dataset lo unna images list theeskundham
image_files = [f for f in os.listdir(image_dir) if f.lower().endswith(('.jpg', '.jpeg'))]
print(f"Mawa, total {len(image_files)} images dhorikai.")

clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))

count = 0
for filename in image_files:
    # 1. Image processing (same as before)
    img_path = os.path.join(image_dir, filename)
    img = cv2.imread(img_path)
    
    if img is None:
        print(f"Warning: {filename} load avvaledu!")
        continue

    denoised = cv2.GaussianBlur(img, (5, 5), 0)
    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l2 = clahe.apply(l)
    lab = cv2.merge((l2, a, b))
    final_img = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    cv2.imwrite(os.path.join(output_img_dir, filename), final_img)

    # 2. Mask finding logic - Matching both .jpg and .png extensions
    base_name = os.path.splitext(filename)[0]
    mask_path = os.path.join(mask_dir, base_name + '.png') # standard Kvasir format
    
    if not os.path.exists(mask_path):
        mask_path = os.path.join(mask_dir, base_name + '.jpg') # some datasets have jpg masks

    if os.path.exists(mask_path):
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        # Threshold petti polyp ni highlight cheddam
        _, thresh = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        label_path = os.path.join(output_label_dir, base_name + '.txt')
        with open(label_path, 'w') as f:
            for cnt in contours:
                # Chinna noise contours ni avoid cheyadaniki (min area check)
                if cv2.contourArea(cnt) < 100: continue
                
                x, y, w, h = cv2.boundingRect(cnt)
                img_h, img_w = mask.shape
                x_c, y_c = (x + w/2)/img_w, (y + h/2)/img_h
                nw, nh = w/img_w, h/img_h
                f.write(f"0 {x_c:.6f} {y_c:.6f} {nw:.6f} {nh:.6f}\n")
        count += 1
    else:
        print(f"Mask missing for: {filename}")

print(f"Mawa, successful ga {count} labels create ayyayi! 🔥")