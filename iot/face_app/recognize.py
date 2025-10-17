import cv2
import json
import numpy as np
import requests
import uuid
import datetime as dt
import time
from collections import deque, Counter
from pathlib import Path

BASE_DIR        = Path(__file__).resolve().parent
CASCADE_FRONTAL = str(BASE_DIR / "haar" / "haarcascade_frontalface_default.xml")
CASCADE_PROFILE = str(BASE_DIR / "haar" / "haarcascade_profileface.xml")
MODEL_PATH      = str(BASE_DIR / "models" / "lbph.yml")
LABELS_PATH     = str(BASE_DIR / "models" / "labels.json")
VIDEO           = str(BASE_DIR / "videos" / "Vargas.mov")

API_EVENTS_URL  = "http://localhost:8000/events"

TARGET_SIZE = (200, 200)
THRESHOLD   = 80.0      
DET_SCALE   = 1.1       
DET_NEIGH   = 4
DET_MIN     = (80, 80)  
EXPAND      = 1.25      
SMOOTH_N    = 7         
USE_CLAHE   = False     

EVENT_DEBOUNCE_SEC = 2.0

DEVICE_ID       = "lab-notebook-01"
TARGET_ACCOUNT  = "guilherme" 


def send_event(user_name: str,
               label_id: int,
               conf: float,
               decision: str,
               source: str,
               frame: int,
               device_id: str,
               notes: str | None = None,
               target_user: str | None = None,
               outcome: str | None = None) -> None:
    payload = {
        "event_id": str(uuid.uuid4()),
        "ts": dt.datetime.utcnow().isoformat() + "Z",
        "user_name": user_name,
        "label_id": int(label_id),
        "confidence": float(conf),
        "decision": decision,     
        "source": source,
        "frame": int(frame),
        "device_id": device_id,
        "notes": notes,
        "target_user": target_user,
        "outcome": outcome
    }
    try:
        requests.post(API_EVENTS_URL, json=payload, timeout=2)
    except Exception:
        pass


def expand_box(x, y, w, h, W, H, scale=1.25):
    cx, cy = x + w / 2.0, y + h / 2.0
    nw, nh = w * scale, h * scale
    nx = int(max(0, cx - nw / 2.0))
    ny = int(max(0, cy - nh / 2.0))
    nx2 = int(min(W, cx + nw / 2.0))
    ny2 = int(min(H, cy + nh / 2.0))
    return nx, ny, max(1, nx2 - nx), max(1, ny2 - ny)


def best_face_union(faces_all):
    if not faces_all:
        return None
    return max(faces_all, key=lambda r: r[2] * r[3])


detF = cv2.CascadeClassifier(CASCADE_FRONTAL)
detP = cv2.CascadeClassifier(CASCADE_PROFILE)
if detF.empty() or detP.empty():
    raise RuntimeError("Falha ao carregar cascades. Verifique caminhos dos XMLs.")

rec = cv2.face.LBPHFaceRecognizer_create()
rec.read(MODEL_PATH)

with open(LABELS_PATH, "r", encoding="utf-8") as f:
    labels = {int(k): v for k, v in json.load(f).items()}

cap = cv2.VideoCapture(VIDEO)
if not cap.isOpened():
    raise RuntimeError(f"Não foi possível abrir o vídeo: {VIDEO}")

clahe = cv2.createCLAHE(2.0, (8, 8)) if USE_CLAHE else None

tracker = None
have_track = False

vote_buf = deque(maxlen=SMOOTH_N)

last_sent_name = None
last_sent_time = 0.0

print("[INFO] Pressione 'q' para sair.")
frame_id = 0

while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame_id += 1

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape[:2]

    facesF = detF.detectMultiScale(gray, DET_SCALE, DET_NEIGH, minSize=DET_MIN)

    facesRight = detP.detectMultiScale(gray, DET_SCALE, DET_NEIGH, minSize=DET_MIN)

    flipped = cv2.flip(gray, 1)
    facesLeft_f = detP.detectMultiScale(flipped, DET_SCALE, DET_NEIGH, minSize=DET_MIN)
    facesLeft = []
    for (x, y, w, h) in facesLeft_f:
        facesLeft.append((W - x - w, y, w, h))

    all_faces = list(facesF) + list(facesRight) + facesLeft
    face = best_face_union(all_faces)

    predicted_name = "desconhecido"
    predicted_conf = 9999.0
    predicted_id = -1

    if face is not None:
        x, y, w, h = face
        ex, ey, ew, eh = expand_box(x, y, w, h, W, H, EXPAND)

        roi = gray[ey:ey + eh, ex:ex + ew]
        if roi.size > 0:
            if clahe is not None:
                roi = clahe.apply(roi)
            roi = cv2.resize(roi, TARGET_SIZE)

            label_id, conf = rec.predict(roi)
            name = labels.get(label_id, "desconhecido")
            is_known = conf <= THRESHOLD

            vote_buf.append(name if is_known else "desconhecido")
            final, _ = Counter(vote_buf).most_common(1)[0]

            final_known = (final != "desconhecido")
            color = (0, 255, 0) if final_known else (0, 0, 255)
            status = "Face ID Reconhecido" if final_known else "Face ID Irreconhecível"

            cv2.rectangle(frame, (ex, ey), (ex + ew, ey + eh), color, 2)
            cv2.putText(frame, f"{status}", (ex, ey - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

            tracker = cv2.TrackerCSRT_create()
            tracker.init(frame, (ex, ey, ew, eh))
            have_track = True

            predicted_name = final
            predicted_conf = conf
            predicted_id = label_id

    else:
        if have_track and tracker is not None:
            ok_t, box = tracker.update(frame)
            if ok_t:
                ex, ey, ew, eh = map(int, box)
                roi = gray[ey:ey + eh, ex:ex + ew]
                if roi.size > 0:
                    if clahe is not None:
                        roi = clahe.apply(roi)
                    roi = cv2.resize(roi, TARGET_SIZE)
                    label_id, conf = rec.predict(roi)
                    name = labels.get(label_id, "desconhecido")
                    is_known = conf <= THRESHOLD
                    vote_buf.append(name if is_known else "desconhecido")
                    final, _ = Counter(vote_buf).most_common(1)[0]
                    color = (0, 255, 0) if final != "desconhecido" else (0, 0, 255)
                    text = f"{final} ({conf:.0f})"
                    cv2.rectangle(frame, (ex, ey), (ex + ew, ey + eh), color, 2)
                    cv2.putText(frame, text, (ex, ey - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

                    predicted_name = final
                    predicted_conf = conf
                    predicted_id = label_id
            else:
                have_track = False
                tracker = None

    decision = "known" if predicted_name != "desconhecido" else "unknown"

    if decision == "known" and predicted_name == TARGET_ACCOUNT:
        outcome = "success"
    elif decision == "known":
        outcome = "fail_known_other"
    else:
        outcome = "fail_unknown"

    now = time.time()
    should_send = False
    if predicted_name != last_sent_name:
        should_send = True
    elif (now - last_sent_time) >= EVENT_DEBOUNCE_SEC:
        should_send = True

    if should_send:
        send_event(
            predicted_name,
            predicted_id if predicted_id is not None else -1,
            predicted_conf if predicted_conf is not None else 9999.0,
            decision,
            VIDEO,
            frame_id,
            DEVICE_ID,
            notes=f"tracker:{have_track};clahe:{bool(clahe)}",
            target_user=TARGET_ACCOUNT,     
            outcome=outcome                 
        )
        last_sent_name = predicted_name
        last_sent_time = now

    cv2.imshow("Reconhecimento em vídeo (multi-ângulo + tracker)", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()