import cv2
import json
import base64
import time
import numpy as np
from pathlib import Path
from datetime import date
import face_recognition

BASE_DIR = Path(__file__).resolve().parent

KNOWN_FACES_DIR = BASE_DIR / "known_faces"
INTEGRATION_OUT = BASE_DIR / "integration_output.json"
REPORT_HTML_OUT = BASE_DIR / "report.html"

SCHOOL_NAME = "Demo School"
MATCH_THRESHOLD = 0.55
MAX_KEYFRAMES = 20


# find video file in folder
def find_video():
    for f in BASE_DIR.iterdir():
        if f.name.lower() == "video_sample_1.mov":
            return f
    for f in BASE_DIR.iterdir():
        if f.suffix.lower() in [".mov", ".mp4", ".avi"]:
            return f
    return None


VIDEO_PATH = find_video()


# load known faces
def load_known_faces(folder):
    known = {}

    for file in folder.iterdir():
        if file.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
            continue

        img = face_recognition.load_image_file(str(file))
        enc = face_recognition.face_encodings(img)

        if enc:
            known.setdefault(file.stem, []).extend(enc)

    print("Loaded", len(known), "known identities")
    return known


# extract frames from video
def extract_keyframes(video_path, max_frames):
    cap = cv2.VideoCapture(str(video_path))

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, total // max_frames) if total > 0 else 10

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    frames = []
    idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if idx % step == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            enhanced = clahe.apply(gray)
            frame = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)

            frame = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
            frames.append((idx, frame))

            if len(frames) >= max_frames:
                break

        idx += 1

    cap.release()
    return frames


# detect faces and match with known
def detect_and_match(frame, known, threshold, unknown_db):
    detections = []

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    locs = face_recognition.face_locations(rgb, model="hog")
    encs = face_recognition.face_encodings(rgb, locs)

    for (top, right, bottom, left), enc in zip(locs, encs):

        if (bottom - top) < 30:
            continue

        best_dist = 1.0
        best_name = None

        for name, enc_list in known.items():
            d = np.min(face_recognition.face_distance(enc_list, enc))
            if d < best_dist:
                best_dist = d
                best_name = name

        if best_dist < threshold:
            name = best_name
            matched = True
            conf = round(1 - best_dist, 3)
        else:
            matched = False
            conf = 0.0

            assigned = False
            for i, u in enumerate(unknown_db):
                if face_recognition.face_distance([u], enc)[0] < 0.6:
                    name = f"UNKNOWN_{i+1:03d}"
                    assigned = True
                    break

            if not assigned:
                unknown_db.append(enc)
                name = f"UNKNOWN_{len(unknown_db):03d}"

        crop = frame[top:bottom, left:right]
        if crop.size == 0:
            continue

        detections.append({
            "name": name,
            "matched": matched,
            "confidence": conf,
            "bbox": (left, top, right-left, bottom-top),
            "face_crop": crop
        })

    return detections


# brightness score
def brightness(face):
    gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    return (np.mean(gray) / 255) * 100


# eye openness using edges
def eye_openness(face):
    gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    upper = gray[:gray.shape[0]//2]
    edge = cv2.Laplacian(upper, cv2.CV_64F).var()
    return min(edge / 15, 100)


# movement using optical flow
def movement(prev, curr, bbox):
    if prev is None:
        return 0.0

    x, y, w, h = bbox

    try:
        p = cv2.cvtColor(prev[y:y+h, x:x+w], cv2.COLOR_BGR2GRAY)
        c = cv2.cvtColor(curr[y:y+h, x:x+w], cv2.COLOR_BGR2GRAY)

        if p.shape != c.shape or p.size == 0:
            return 0.0

        flow = cv2.calcOpticalFlowFarneback(
            p, c, None, 0.5, 3, 15, 3, 5, 1.2, 0
        )

        mag = np.mean(np.sqrt(flow[..., 0]**2 + flow[..., 1]**2))
        return min(mag * 80, 100)

    except:
        return 0.0


# encode image to base64
def encode(img):
    img = cv2.resize(img, (200, 200))
    _, buf = cv2.imencode(".jpg", img)
    return base64.b64encode(buf).decode()


# classify energy
def verdict(score):
    if score >= 70:
        return "high"
    elif score >= 40:
        return "moderate"
    else:
        return "low"


# group detections per person
def aggregate(all_detections):
    grouped = {}

    for d in all_detections:
        grouped.setdefault(d["name"], []).append(d)

    persons = []
    idx = 1

    all_b, all_e, all_m = [], [], []

    for dets in grouped.values():
        all_b.append(np.mean([d["brightness"] for d in dets]))
        all_e.append(np.mean([d["eye"] for d in dets]))
        all_m.append(np.mean([d["movement"] for d in dets]))

    min_b, max_b = min(all_b), max(all_b)
    min_e, max_e = min(all_e), max(all_e)
    min_m, max_m = min(all_m), max(all_m)

    def norm(x, mn, mx):
        return (x - mn) / (mx - mn + 1e-6) * 100

    for name, dets in grouped.items():

        b = norm(np.mean([d["brightness"] for d in dets]), min_b, max_b)
        e = norm(np.mean([d["eye"] for d in dets]), min_e, max_e)
        m = norm(np.mean([d["movement"] for d in dets]), min_m, max_m)

        energy = round(b*0.3 + e*0.4 + m*0.3, 1)

        best = max(dets, key=lambda d: np.var(d["face_crop"]))

        if dets[0]["matched"]:
            v = verdict(energy)
        else:
            v = "unknown"

        persons.append({
            "person_id": f"SCHOOL_P{idx:04d}",
            "name": name,
            "matched": dets[0]["matched"],
            "match_confidence": round(np.mean([d["confidence"] for d in dets]), 3),
            "profile_image_b64": encode(best["face_crop"]),
            "frames_detected": len(dets),
            "energy_score": energy,
            "energy_breakdown": {
                "face_brightness": round(b,1),
                "eye_openness": round(e,1),
                "movement_activity": round(m,1)
            },
            "verdict": v,
            "first_seen_frame": min([d["frame_idx"] for d in dets]),
            "last_seen_frame": max([d["frame_idx"] for d in dets])
        })

        idx += 1

    return persons


# generate html report
def generate_html(persons):
    matched = [p for p in persons if p["matched"]]
    unknown = [p for p in persons if not p["matched"]]

    html = """
    <html>
    <head>
    <style>
    body {
        font-family: Arial;
        background: #f4f6f9;
        padding: 20px;
    }

    h1 {
        text-align: center;
    }

    h2 {
        margin-top: 40px;
        border-bottom: 2px solid #ccc;
        padding-bottom: 5px;
    }

    .container {
        display: flex;
        flex-wrap: wrap;
        gap: 20px;
    }

    .card {
        background: white;
        border-radius: 12px;
        padding: 15px;
        width: 220px;
        text-align: center;
        box-shadow: 0 4px 10px rgba(0,0,0,0.15);
        transition: transform 0.2s;
    }

    .card:hover {
        transform: scale(1.05);
    }

    img {
        width: 110px;
        height: 110px;
        border-radius: 10px;
        object-fit: cover;
    }

    .energy {
        margin-top: 10px;
        font-weight: bold;
    }

    .bar {
        height: 20px;
        background: #ddd;
        border-radius: 10px;
        overflow: hidden;
        margin-top: 10px;
    }

    .fill {
        height: 100%;
        color: white;
        font-size: 12px;
        line-height: 20px;
        text-align: center;
    }

    .high {
        background: #2ecc71;
    }

    .moderate {
        background: #f39c12;
    }

    .low {
        background: #e74c3c;
    }

    .unknown {
        background: #7f8c8d;
    }

    .tag {
        margin-top: 8px;
        padding: 4px 8px;
        border-radius: 6px;
        color: white;
        font-size: 12px;
        display: inline-block;
    }

    </style>
    </head>

    <body>

    <h1>Energy Report</h1>

    <h2>Matched Persons</h2>
    <div class="container">
    """

    # -------- MATCHED --------
    for p in matched:
        html += f"""
        <div class="card">
            <h3>{p['name']}</h3>

            <img src="data:image/jpeg;base64,{p['profile_image_b64']}" />

            <div class="energy">Energy: {p['energy_score']}</div>

            <div class="bar">
                <div class="fill {p['verdict']}" style="width:{p['energy_score']}%">
                    {p['energy_score']}
                </div>
            </div>

            <div class="tag {p['verdict']}">
                {p['verdict'].upper()}
            </div>
        </div>
        """

    html += "</div>"

    # -------- UNKNOWN --------
    html += """
    <h2>Unknown Persons</h2>
    <div class="container">
    """

    for p in unknown:
        html += f"""
        <div class="card">
            <h3>{p['name']}</h3>

            <img src="data:image/jpeg;base64,{p['profile_image_b64']}" />

            <div class="energy">Energy: {p['energy_score']}</div>

            <div class="bar">
                <div class="fill unknown" style="width:{p['energy_score']}%">
                    {p['energy_score']}
                </div>
            </div>

            <div class="tag unknown">
                UNKNOWN
            </div>
        </div>
        """

    html += "</div></body></html>"

    with open(REPORT_HTML_OUT, "w") as f:
        f.write(html)

# write json
def write_json(persons, t):
    with open(INTEGRATION_OUT, "w") as f:
        json.dump({
            "source": "p1_identity_energy",
            "school": SCHOOL_NAME,
            "date": str(date.today()),
            "video_file": str(VIDEO_PATH),
            "total_persons_matched": sum(p["matched"] for p in persons),
            "total_persons_unknown": sum(not p["matched"] for p in persons),
            "processing_time_sec": t,
            "persons": persons
        }, f, indent=2)


# main
if __name__ == "__main__":
    t0 = time.time()

    if VIDEO_PATH is None:
        print("No video found")
        exit()

    known = load_known_faces(KNOWN_FACES_DIR)
    frames = extract_keyframes(VIDEO_PATH, MAX_KEYFRAMES)

    all_detections = []
    prev = None
    unknown_db = []

    for fid, frame in frames:
        dets = detect_and_match(frame, known, MATCH_THRESHOLD, unknown_db)

        for d in dets:
            d["frame_idx"] = fid
            d["brightness"] = brightness(d["face_crop"])
            d["eye"] = eye_openness(d["face_crop"])
            d["movement"] = movement(prev, frame, d["bbox"])

        all_detections.extend(dets)
        prev = frame

    persons = aggregate(all_detections)

    t = round(time.time() - t0, 2)

    write_json(persons, t)
    generate_html(persons)

    print("Done in", t, "sec")