# test_plate.py
import cv2
from yolov5.plate_detect import save_plate_screenshots

# Load test image
frame = cv2.imread("test_plate.jpg")  # change with your test image name

# Detect & Save plates
saved_files = save_plate_screenshots(frame)

print("✅ Saved Plate Screenshots:")
for f in saved_files:
    print(f)
