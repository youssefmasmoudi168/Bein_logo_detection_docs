# Bein Logo Detection

This project detects the presence of the Bein logo in images using a combination of template matching and YOLO (You Only Look Once) object detection.

## Requirements

*   Python 3.6 or higher
*   pip

Install the required Python packages using the following command:

```bash
pip install -r requirements.txt
```

The `requirements.txt` file includes the following dependencies:

*   `ultralytics`
*   `opencv-python-headless`
*   `numpy`
*   `opencv-python`
*   `opencv-contrib-python`

## Usage

1.  Make sure you have the `best.pt` weights file in the project directory. This file contains the trained YOLO model.
2.  Place the template images (e.g., `1280x720.png`, `1920x1080.png`) in the `templates` directory.
3.  Run the `logo_detector.py` script.

```bash
python logo_detector.py
```

The script will prompt you to enter the path to an image. After processing the image, the script will output the detected logo information, including the class, confidence, and bounding box coordinates. To exit the script, type `exit`.

## Configuration

The following parameters can be configured in the `logo_detector.py` script:

*   `WEIGHTS_PATH`: Path to the YOLO weights file (default: `"./best.pt"`).
*   `TEMPLATES_DIR`: Directory containing the template images (default: `"./templates"`).
*   `BLACK_THRESHOLD`: Threshold for determining if an image is black (default: `15`).
*   `TEMPLATE_MATCH_THRESHOLD`: Threshold for template matching (default: `0.6`).
*   `CONF_THRESHOLD_YOLO`: Confidence threshold for YOLO detection (default: `0.25`).

## Algorithm

The script uses the following algorithm to detect the Bein logo:

1.  Check if the image is mostly black. If so, it is classified as a "Black Image".
2.  Perform template matching using the images in the `templates` directory. If a match is found with a confidence above the `TEMPLATE_MATCH_THRESHOLD`, the logo is detected using template matching.
3.  If no template match is found, run the YOLO model to detect the logo.
