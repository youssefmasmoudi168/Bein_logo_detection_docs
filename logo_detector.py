import os
import cv2
import numpy as np
from ultralytics import YOLO

# --------------------
# CONFIG
# --------------------
WEIGHTS_PATH = "./best.pt"  # path to your YOLO weights
TEMPLATES_DIR = "./templates"      # directory with template images
BLACK_THRESHOLD = 15
TEMPLATE_MATCH_THRESHOLD = 0.6
CONF_THRESHOLD_YOLO = 0.25

# --------------------
# Helper functions
# --------------------
def is_black_image(image, threshold=BLACK_THRESHOLD):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return np.mean(gray) < threshold

def template_match(image, templates_dir=TEMPLATES_DIR, threshold=TEMPLATE_MATCH_THRESHOLD):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    template_files = [f for f in os.listdir(templates_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

    for fname in template_files:
        template_path = os.path.join(templates_dir, fname)
        template = cv2.imread(template_path, 0)
        if template is None:
            continue

        result = cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(result)
        if max_val >= threshold:
            h, w = template.shape
            x1, y1 = max_loc
            x2, y2 = x1 + w, y1 + h
            return {
                "name": "Bein Image",
                "class": -1,
                "Method": "Template Matching",
                "confidence": float(max_val),
                "box": {"x1": float(x1), "y1": float(y1), "x2": float(x2), "y2": float(y2)}
            }
    return None

# --------------------
# Load YOLO model
# --------------------
yolo_model = YOLO(WEIGHTS_PATH)
print(f"✅ YOLO model loaded from {WEIGHTS_PATH}")

def run_yolo(image_path, conf=CONF_THRESHOLD_YOLO):
    results = yolo_model.predict(image_path, conf=conf, verbose=False)
    predictions = []
    for r in results:
        for box in r.boxes:
            predictions.append({
                "name": "Bein Image",
                "class": int(box.cls),
                "Method": "YOLO Detection",
                "confidence": float(box.conf.item()),
                "box": {
                    "x1": float(box.xyxy[0][0]),
                    "y1": float(box.xyxy[0][1]),
                    "x2": float(box.xyxy[0][2]),
                    "y2": float(box.xyxy[0][3]),
                }
            })
    return predictions

# --------------------
# Main loop
# --------------------
while True:
    img_path = input("Enter image path (or 'exit' to quit): ").strip()
    if img_path.lower() == "exit":
        break
    if not os.path.exists(img_path):
        print("⚠️ File does not exist. Try again.")
        continue

    image = cv2.imread(img_path)
    if image is None:
        print("⚠️ Failed to read image. Try again.")
        continue

    # Step 1: Black image
    if is_black_image(image):
        print([{"name": "Black Image", "class": -2, "confidence": 1.0, "box": None}])
        continue

    # Step 2: Template match
    match = template_match(image)
    if match:
        print([match])
        continue

    # Step 3: YOLO prediction
    preds = run_yolo(img_path)
    print(preds)
