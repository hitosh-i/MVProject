import cv2
import numpy as np
import tensorflow as tf
import tensorflow_hub as hub
import random

print("Loading detection model...")
detector = hub.load("https://tfhub.dev/tensorflow/ssd_mobilenet_v2/2")
print("Detection model loaded successfully!")

TRASH_CLASSES = ["trash", "recycling", "compost"]

def load_trash_model():
    return None

def classify_trash(model, crop_bgr):
    label = random.choice(TRASH_CLASSES)
    confidence = 0.0
    return label, confidence

trash_model = load_trash_model()

total_items = 0
correct_items = 0
last_prediction = None

def update_metrics(ground_truth_label):
    global total_items, correct_items, last_prediction
    if last_prediction is None:
        print("No prediction yet, ignoring key.")
        return
    pred_label, _ = last_prediction
    total_items += 1
    if pred_label == ground_truth_label:
        correct_items += 1
    print(f"GT: {ground_truth_label}, Pred: {pred_label}, "
          f"total={total_items}, correct={correct_items}")


def get_accuracy():
    if total_items == 0:
        return 0.0
    return correct_items / total_items * 100.0

def preprocess_frame(frame_bgr):
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    img = cv2.resize(rgb, (320, 320))
    return np.expand_dims(img.astype(np.uint8), axis=0)

def get_best_detection(detections, score_thresh=0.5):
    boxes = detections['detection_boxes'][0].numpy()
    scores = detections['detection_scores'][0].numpy()

    best_idx = -1
    best_score = score_thresh
    for i, s in enumerate(scores):
        if s > best_score:
            best_score = s
            best_idx = i

    if best_idx == -1:
        return None, None

    return boxes[best_idx], best_score

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: could not open webcam.")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    input_tensor = tf.convert_to_tensor(preprocess_frame(frame))
    detections = detector(input_tensor)

    box, score = get_best_detection(detections, score_thresh=0.5)

    h, w, _ = frame.shape
    display_text = "No item detected"

    if box is not None:
        ymin, xmin, ymax, xmax = box
        x1, y1 = int(xmin * w), int(ymin * h)
        x2, y2 = int(xmax * w), int(ymax * h)

        crop = frame[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
        if crop.size > 0:
            label, conf = classify_trash(trash_model, crop)
            last_prediction = (label, conf)

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            display_text = f"{label.upper()} (det score: {score:.2f})"

    cv2.putText(frame, "Trash Sorting Assistant", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.putText(frame, display_text, (10, 55),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.putText(frame, f"Accuracy: {get_accuracy():.1f}% (n={total_items})",
                (10, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.putText(frame, "Keys: [T]rash [R]ecycling [C]ompost [Q]uit",
                (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

    cv2.imshow("Trash Sorting Assistant - NVIDIA Demo", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('t'):
        update_metrics("trash")
    elif key == ord('r'):
        update_metrics("recycling")
    elif key == ord('c'):
        update_metrics("compost")

cap.release()
cv2.destroyAllWindows()
