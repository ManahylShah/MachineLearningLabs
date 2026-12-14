import os, urllib.request
import cv2
import numpy as np
import matplotlib.pyplot as plt
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, ConfusionMatrixDisplay

MODEL = "hand_landmarker.task"
if not os.path.exists(MODEL):
    urllib.request.urlretrieve("https://storage.googleapis.com/mediapipe-models/"
        "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task", MODEL)
detector = vision.HandLandmarker.create_from_options(
    vision.HandLandmarkerOptions(base_options=BaseOptions(model_asset_path=MODEL), num_hands=1))
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

def read():
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("Camera not available")
    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]
    res = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                                   data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    if not res.hand_landmarks:
        return frame, None, None
    pts = np.array([[p.x * w, p.y * h, p.z * w] for p in res.hand_landmarks[0]])
    for x, y, _ in pts:
        cv2.circle(frame, (int(x), int(y)), 5, (0, 255, 0), -1)
    rel = pts - pts[0]
    return frame, pts, (rel / np.linalg.norm(rel, axis=1).max()).ravel()

def write(frame, msg, y=40):
    cv2.putText(frame, msg, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

# ---- Record 10 samples per gesture ----
X, Y = [], []
for gesture in ["open_hand", "fist", "pointing"]:
    count = 0
    while count < 10:
        frame, pts, feat = read()
        write(frame, f"Show {gesture}, press SPACE: {count}/10")
        cv2.imshow("Lab 13", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            raise SystemExit
        if key == ord(" ") and feat is not None:
            X.append(feat); Y.append(gesture); count += 1
            if count == 1:
                cv2.imwrite(f"{gesture}.png", frame)   # screenshot for report

# ---- Train and evaluate ----
X_tr, X_te, y_tr, y_te = train_test_split(X, Y, test_size=0.3, stratify=Y, random_state=42)
model = KNeighborsClassifier(3).fit(X_tr, y_tr)
pred = model.predict(X_te)
accuracy = accuracy_score(y_te, pred)
print("Accuracy:", round(accuracy, 3))
ConfusionMatrixDisplay.from_predictions(y_te, pred)
plt.title(f"Accuracy: {accuracy:.0%}")
plt.savefig("confusion_matrix.png")
plt.close()
model.fit(X, Y)

# ---- Live AR demo (q to quit) ----
menu = False
saved = set()
while True:
    frame, pts, feat = read()
    h, w = frame.shape[:2]
    obj = (w - 100, 120)
    cv2.rectangle(frame, (obj[0] - 40, obj[1] - 40), (obj[0] + 40, obj[1] + 40), (255, 120, 0), -1)
    gesture = None
    if feat is not None:
        gesture = model.predict([feat])[0]
    if gesture == "open_hand":
        menu = True
    elif gesture == "fist":
        menu = False
    elif gesture == "pointing":
        tip = (int(pts[8][0]), int(pts[8][1]))
        cv2.arrowedLine(frame, tip, obj, (0, 255, 255), 6)
        cv2.circle(frame, obj, 75, (0, 255, 255), 3)
    if menu:
        cv2.rectangle(frame, (20, 80), (250, 260), (120, 60, 0), -1)
        for i, item in enumerate(["MENU", "1. Info", "2. Settings", "3. Exit"]):
            write(frame, item, 115 + i * 40)
    write(frame, f"Gesture: {gesture or '-'}")
    if gesture and gesture not in saved:
        saved.add(gesture)
    elif gesture and not os.path.exists(f"AR_{gesture}.png"):
        cv2.imwrite(f"AR_{gesture}.png", frame)
    cv2.imshow("Lab 13", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()