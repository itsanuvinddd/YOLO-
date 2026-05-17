import tkinter as tk
import customtkinter as ctk
import threading
import cv2
import time
import numpy as np
import requests
from ultralytics import YOLO
from PIL import Image, ImageTk
from collections import defaultdict, deque

# ----------------------------
# CONFIGURATION
# ----------------------------

dangerous_animals = ["tiger", "lion", "bear", "elephant", "polarbear", "brownbear",
                     "leopard", "cheetah", "jaguar", "crocodile", "snake", "hippopotamus"]
alert_confidence = 0.40

cooldown_seconds = 10
last_alert_time = 0

running = False
camera = None
latest_frame = None
camera_source = 0
send_notifications = True
log_messages = []

# Detection smoothing: track recent detections per label
detection_history = defaultdict(lambda: deque(maxlen=12))
SMOOTHING_THRESHOLD = 5  # must appear in N of last 12 frames to be confirmed

# Confusion groups: visually similar species that the model often confuses
# If a detection falls in a confusion group, require higher confidence
CONFUSION_GROUPS = {
    "big_cats": {"lion", "leopard", "cheetah", "tiger", "jaguar", "lynx"},
    "bears":    {"bear", "polarbear", "brownbear", "panda"},
    "primates": {"monkey"},
    "birds":    {"eagle", "owl", "raven", "magpie", "woodpecker", "swan", "goose", "duck",
                 "canary", "ostrich", "turkey"},
}

# Per-class minimum confidence — classes prone to misidentification need higher thresholds
CLASS_MIN_CONFIDENCE = {
    "lion": 0.50,
    "leopard": 0.50,
    "cheetah": 0.50,
    "tiger": 0.50,
    "jaguar": 0.50,
    "lynx": 0.50,
    "monkey": 0.50,
    "bear": 0.45,
    "polarbear": 0.45,
    "brownbear": 0.45,
}
DEFAULT_MIN_CONFIDENCE = 0.35  # for classes not in the override map

# FPS tracking
fps_counter = 0
fps_value = 0.0
fps_last_time = time.time()

# ntfy topic
ntfy_topic = "my-custom-topic"

# Load models
model = YOLO("best.pt")
person_model = YOLO("yolov8n.pt")

# ----------------------------
# DRAWING HELPERS
# ----------------------------

def draw_rounded_rect(img, pt1, pt2, color, radius=6, thickness=-1):
    """Draw a filled rounded rectangle on the image."""
    x1, y1 = pt1
    x2, y2 = pt2
    r = min(radius, (x2-x1)//2, (y2-y1)//2)
    if r < 1:
        cv2.rectangle(img, pt1, pt2, color, thickness)
        return
    # Draw the rectangles and circles that form a rounded rect
    cv2.rectangle(img, (x1+r, y1), (x2-r, y2), color, thickness)
    cv2.rectangle(img, (x1, y1+r), (x2, y2-r), color, thickness)
    cv2.circle(img, (x1+r, y1+r), r, color, thickness)
    cv2.circle(img, (x2-r, y1+r), r, color, thickness)
    cv2.circle(img, (x1+r, y2-r), r, color, thickness)
    cv2.circle(img, (x2-r, y2-r), r, color, thickness)

def draw_label(frame, text, conf, x1, y1, x2, y2, color, is_dangerous=False):
    """Draw a professional bounding box with filled label background and confidence bar."""
    # Thicker box for dangerous animals
    box_thickness = 3 if is_dangerous else 2

    # Draw bounding box with rounded corners effect
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, box_thickness)

    # Corner accents (small L-shapes at each corner for a modern look)
    corner_len = min(20, (x2-x1)//4, (y2-y1)//4)
    cv2.line(frame, (x1, y1), (x1+corner_len, y1), color, box_thickness+1)
    cv2.line(frame, (x1, y1), (x1, y1+corner_len), color, box_thickness+1)
    cv2.line(frame, (x2, y1), (x2-corner_len, y1), color, box_thickness+1)
    cv2.line(frame, (x2, y1), (x2, y1+corner_len), color, box_thickness+1)
    cv2.line(frame, (x1, y2), (x1+corner_len, y2), color, box_thickness+1)
    cv2.line(frame, (x1, y2), (x1, y2-corner_len), color, box_thickness+1)
    cv2.line(frame, (x2, y2), (x2-corner_len, y2), color, box_thickness+1)
    cv2.line(frame, (x2, y2), (x2, y2-corner_len), color, box_thickness+1)

    # Label background
    label_text = f"{text} {conf:.0%}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.55
    font_thickness = 2
    (tw, th), baseline = cv2.getTextSize(label_text, font, font_scale, font_thickness)

    label_h = th + baseline + 12
    label_w = tw + 14

    # Confidence bar width
    bar_w = max(60, label_w)
    total_w = max(label_w, bar_w)

    # Label + confidence bar background
    bg_y1 = max(0, y1 - label_h - 14)
    bg_y2 = y1
    bg_x1 = x1
    bg_x2 = x1 + total_w

    # Semi-transparent background using overlay
    overlay = frame.copy()
    draw_rounded_rect(overlay, (bg_x1, bg_y1), (bg_x2, bg_y2), color, radius=6, thickness=-1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    # Draw text
    cv2.putText(frame, label_text, (bg_x1 + 7, bg_y2 - 16),
                font, font_scale, (255, 255, 255), font_thickness, cv2.LINE_AA)

    # Confidence bar
    bar_y = bg_y2 - 8
    bar_x_start = bg_x1 + 6
    bar_full_w = total_w - 12
    bar_fill_w = int(bar_full_w * conf)

    cv2.rectangle(frame, (bar_x_start, bar_y), (bar_x_start + bar_full_w, bar_y + 4), (50, 50, 50), -1)
    bar_color = (0, 255, 0) if conf > 0.7 else (0, 200, 255) if conf > 0.4 else (0, 100, 255)
    cv2.rectangle(frame, (bar_x_start, bar_y), (bar_x_start + bar_fill_w, bar_y + 4), bar_color, -1)

    # Danger icon
    if is_dangerous and conf > alert_confidence:
        icon_x = bg_x2 + 5
        icon_y = bg_y1 + (label_h // 2)
        cv2.putText(frame, "!", (icon_x, icon_y + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)

def draw_hud(frame, fps, detection_count, alert_active):
    """Draw a heads-up display overlay on the frame."""
    h, w = frame.shape[:2]

    # Top bar background
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 32), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    # FPS
    fps_text = f"FPS: {fps:.1f}"
    cv2.putText(frame, fps_text, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 200), 1, cv2.LINE_AA)

    # Detection count
    det_text = f"Detections: {detection_count}"
    cv2.putText(frame, det_text, (140, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

    # Alert indicator
    if alert_active:
        cv2.circle(frame, (w - 20, 16), 8, (0, 0, 255), -1)
        cv2.putText(frame, "ALERT", (w - 80, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2, cv2.LINE_AA)
    else:
        cv2.circle(frame, (w - 20, 16), 8, (0, 180, 0), -1)
        cv2.putText(frame, "OK", (w - 55, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 1, cv2.LINE_AA)

    # Timestamp
    ts = time.strftime("%H:%M:%S")
    cv2.putText(frame, ts, (w // 2 - 30, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)

# ----------------------------
# LOGGING FUNCTION
# ----------------------------

def add_log(message):
    global log_messages
    timestamp = time.strftime("%H:%M:%S")
    log_messages.insert(0, f"[{timestamp}] {message}")
    if len(log_messages) > 50:
        log_messages.pop()
    
    try:
        log_textbox.configure(state="normal")
        log_textbox.delete("1.0", "end")
        log_textbox.insert("1.0", "\n".join(log_messages))
        log_textbox.configure(state="disabled")
    except Exception:
        pass

# ----------------------------
# NTFY ALERT FUNCTION
# ----------------------------

def send_ntfy_alert(animal):
    try:
        url = f"https://ntfy.sh/{ntfy_topic}"

        headers = {
            "Title": "Wildlife Alert",
            "Priority": "5",
            "Tags": "warning,animal"
        }

        message = f"Dangerous animal detected: {animal.upper()}"

        response = requests.post(
            url,
            data=message,
            headers=headers,
            timeout=10
        )

        add_log(f"Sent ntfy notification: {response.status_code}")
    except Exception as e:
        add_log(f"Failed to send notification: {e}")

# ----------------------------
# IOU FUNCTION
# ----------------------------

def iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interW = max(0, xB - xA)
    interH = max(0, yB - yA)
    interArea = interW * interH

    boxAArea = (boxA[2]-boxA[0]) * (boxA[3]-boxA[1])
    boxBArea = (boxB[2]-boxB[0]) * (boxB[3]-boxB[1])

    if boxAArea + boxBArea - interArea == 0:
        return 0

    return interArea / float(boxAArea + boxBArea - interArea)

# ----------------------------
# DETECTION FUNCTION
# ----------------------------

def detect():
    global running, last_alert_time, camera, latest_frame, camera_source
    global send_notifications, fps_counter, fps_value, fps_last_time, detection_history

    source = int(camera_source) if str(camera_source).isdigit() else camera_source
    camera = cv2.VideoCapture(source)

    if not camera.isOpened():
        add_log(f"Camera '{source}' not accessible")
        running = False
        try:
            status_label.configure(text="Stopped", text_color="gray")
        except: pass
        return

    add_log(f"Started detection on camera '{source}'")

    while running:
        ret, frame = camera.read()

        if not ret:
            add_log("Lost connection to camera")
            break

        frame = cv2.resize(frame, (640, 480))

        alert_this_frame = False
        frame_detection_count = 0

        # FPS calculation
        fps_counter += 1
        current_time = time.time()
        elapsed = current_time - fps_last_time
        if elapsed >= 1.0:
            fps_value = fps_counter / elapsed
            fps_counter = 0
            fps_last_time = current_time

        # Track labels seen this frame for smoothing
        labels_this_frame = set()

        # ---------------- HUMAN DETECTION ----------------
        human_boxes = []
        try:
            p_results = person_model(frame, classes=[0], conf=0.5, iou=0.45, verbose=False)
            for pr in p_results:
                for box in pr.boxes:
                    conf = float(box.conf[0])
                    if conf > 0.6:
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        human_boxes.append((x1, y1, x2, y2))
                        person_color = (255, 160, 40)  # orange-blue
                        draw_label(frame, "Person", conf, x1, y1, x2, y2, person_color, is_dangerous=False)
                        frame_detection_count += 1
        except:
            pass

        # ---------------- ANIMAL DETECTION ----------------
        # Raised conf to 0.35 to filter noisy low-confidence predictions
        results = model(frame, conf=0.35, iou=0.40, augment=False, verbose=False)

        # Collect all detections for this frame first (for confusion-group filtering)
        frame_detections = []
        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                label = model.names[cls]
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                frame_detections.append((cls, conf, label, x1, y1, x2, y2))

        # Within each confusion group, if multiple classes compete for overlapping boxes,
        # keep only the highest-confidence detection per region
        filtered_detections = []
        used_indices = set()

        for i, (cls_i, conf_i, label_i, x1_i, y1_i, x2_i, y2_i) in enumerate(frame_detections):
            if i in used_indices:
                continue

            # Find which confusion group this label belongs to
            label_lower_i = label_i.lower()
            group_members = None
            for group_name, members in CONFUSION_GROUPS.items():
                if label_lower_i in members:
                    group_members = members
                    break

            if group_members is not None:
                # Check if other detections in the same group overlap this box
                best_idx, best_conf = i, conf_i
                for j, (cls_j, conf_j, label_j, x1_j, y1_j, x2_j, y2_j) in enumerate(frame_detections):
                    if j == i or j in used_indices:
                        continue
                    if label_j.lower() in group_members:
                        overlap = iou((x1_i, y1_i, x2_i, y2_i), (x1_j, y1_j, x2_j, y2_j))
                        if overlap > 0.3:  # same object detected as two similar classes
                            used_indices.add(j)
                            if conf_j > best_conf:
                                best_idx, best_conf = j, conf_j

                used_indices.add(best_idx)
                filtered_detections.append(frame_detections[best_idx])
            else:
                filtered_detections.append(frame_detections[i])
                used_indices.add(i)

        for cls, conf, label, x1, y1, x2, y2 in filtered_detections:
            # ignore if overlaps human
            skip = False
            for hb in human_boxes:
                if iou((x1, y1, x2, y2), hb) > 0.5:
                    skip = True
                    break
            if skip:
                continue

            label_lower = label.lower()

            # Per-class minimum confidence check
            min_conf = CLASS_MIN_CONFIDENCE.get(label_lower, DEFAULT_MIN_CONFIDENCE)
            if conf < min_conf:
                continue

            is_danger = label_lower in dangerous_animals
            labels_this_frame.add(label_lower)

            # Update detection history for smoothing
            detection_history[label_lower].append(1)

            # Count confirmed recent appearances
            recent_count = sum(detection_history[label_lower])

            # Only draw and act on smoothed (confirmed) detections
            # Must pass BOTH smoothing AND per-class confidence
            if recent_count >= SMOOTHING_THRESHOLD:
                # Color coding
                if is_danger:
                    color = (0, 0, 255)       # red for dangerous
                else:
                    color = (0, 220, 100)      # green for safe

                draw_label(frame, label, conf, x1, y1, x2, y2, color, is_dangerous=is_danger)
                frame_detection_count += 1

                try:
                    detected_label.configure(text=f"Detected: {label} ({conf:.0%})")
                except: pass

                if is_danger and conf > alert_confidence:
                    alert_this_frame = True
                    if current_time - last_alert_time > cooldown_seconds:
                        add_log(f"⚠ ALERT: {label.upper()} ({conf:.0%})")
                        try:
                            status_label.configure(
                                text=f"⚠ {label.upper()} DETECTED!",
                                text_color="red"
                            )
                        except: pass

                        cv2.imwrite("alert.jpg", frame)
                        add_log("Saved alert.jpg")

                        if send_notifications:
                            send_ntfy_alert(label)

                        last_alert_time = current_time

        # Age out labels NOT seen this frame from history
        for lbl in list(detection_history.keys()):
            if lbl not in labels_this_frame:
                detection_history[lbl].append(0)

        # Draw HUD overlay
        draw_hud(frame, fps_value, frame_detection_count, alert_this_frame)

        # Convert BGR to RGB for tkinter
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        latest_frame = rgb_frame
        time.sleep(0.01)

    if camera is not None:
        camera.release()
    add_log("Detection stopped")

# ----------------------------
# BUTTON FUNCTIONS
# ----------------------------

def start_detection():
    global running
    if running:
        return
    running = True
    threading.Thread(target=detect, daemon=True).start()
    status_label.configure(text="Running...", text_color="green")

def stop_detection():
    global running
    running = False
    status_label.configure(text="Stopped", text_color="gray")

def take_snapshot():
    if latest_frame is not None:
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = f"snapshot_{timestamp}.jpg"
        cv2.imwrite(filename, cv2.cvtColor(latest_frame, cv2.COLOR_RGB2BGR))
        add_log(f"Snapshot saved: {filename}")
    else:
        add_log("Error: Camera feed not active")

# ----------------------------
# GUI Dashboard
# ----------------------------

ctk.set_appearance_mode("System")
ctk.set_default_color_theme("blue")

root = ctk.CTk()
root.title("AI Wildlife Alert System - Model Dashboard")
root.geometry("1100x650")
root.resizable(False, False)

# Main container
main_container = ctk.CTkFrame(root, fg_color="transparent")
main_container.pack(fill="both", expand=True, padx=20, pady=20)

# Left Side: Video Feed
video_frame = ctk.CTkFrame(main_container, corner_radius=10)
video_frame.pack(side="left", fill="both", expand=True, padx=(0, 10))

video_label = ctk.CTkLabel(video_frame, text="Camera Feed Not Started", font=ctk.CTkFont(size=18, weight="bold"))
video_label.pack(fill="both", expand=True, padx=10, pady=10)

snapshot_btn = ctk.CTkButton(video_frame, text="📸 Take Snapshot", command=take_snapshot, fg_color="#17a2b8", hover_color="#138496", height=40)
snapshot_btn.pack(pady=10, fill="x", padx=10, side="bottom")

# Right Side: Controls and Logs
right_frame = ctk.CTkFrame(main_container, width=340, corner_radius=10)
right_frame.pack(side="right", fill="y")
right_frame.pack_propagate(False)

title_label = ctk.CTkLabel(right_frame, text="Wildlife Alert", font=ctk.CTkFont(size=22, weight="bold"))
title_label.pack(pady=(15, 5))

status_label = ctk.CTkLabel(right_frame, text="System Ready", font=ctk.CTkFont(size=16, weight="bold"), text_color="#1f6aa5")
status_label.pack(pady=0)

# Settings Scrollable Panel
settings_scroll = ctk.CTkScrollableFrame(right_frame, fg_color="transparent")
settings_scroll.pack(fill="both", expand=True, padx=5, pady=5)

# Camera Source
cam_label = ctk.CTkLabel(settings_scroll, text="Camera Source", font=ctk.CTkFont(size=12, weight="bold"))
cam_label.pack(pady=(10, 0), anchor="w", padx=15)

def update_camera(val):
    global camera_source
    camera_source = val

cam_combo = ctk.CTkComboBox(settings_scroll, values=["0", "1", "2", "http://..."], command=update_camera)
cam_combo.set("0")
cam_combo.pack(pady=(5, 10), padx=15, fill="x")

# Confidence
def update_confidence(val):
    global alert_confidence
    alert_confidence = float(val) / 100.0
    conf_val_label.configure(text=f"{int(val)}%")

conf_label = ctk.CTkLabel(settings_scroll, text="Confidence Threshold", font=ctk.CTkFont(size=12, weight="bold"))
conf_label.pack(pady=(10, 0), anchor="w", padx=15)

conf_val_label = ctk.CTkLabel(settings_scroll, text=f"{int(alert_confidence * 100)}%", font=ctk.CTkFont(size=12))
conf_val_label.pack()

conf_slider = ctk.CTkSlider(settings_scroll, from_=10, to=90, number_of_steps=80, command=update_confidence)
conf_slider.set(alert_confidence * 100)
conf_slider.pack(pady=5, padx=15, fill="x")

# Cooldown
def update_cooldown(val):
    global cooldown_seconds
    cooldown_seconds = int(val)
    cd_val_label.configure(text=f"{cooldown_seconds}s")

cd_label = ctk.CTkLabel(settings_scroll, text="Alert Cooldown", font=ctk.CTkFont(size=12, weight="bold"))
cd_label.pack(pady=(10, 0), anchor="w", padx=15)

cd_val_label = ctk.CTkLabel(settings_scroll, text=f"{cooldown_seconds}s", font=ctk.CTkFont(size=12))
cd_val_label.pack()

cd_slider = ctk.CTkSlider(settings_scroll, from_=5, to=60, number_of_steps=55, command=update_cooldown)
cd_slider.set(cooldown_seconds)
cd_slider.pack(pady=5, padx=15, fill="x")

# Notifications Toggle
def update_notifications():
    global send_notifications
    send_notifications = bool(notif_switch.get())

notif_switch = ctk.CTkSwitch(settings_scroll, text="Send Push Notifications", command=update_notifications)
notif_switch.select()
notif_switch.pack(pady=15, padx=15, anchor="w")

# Logs
log_label = ctk.CTkLabel(settings_scroll, text="Activity Log", font=ctk.CTkFont(size=12, weight="bold"))
log_label.pack(pady=(10, 0), anchor="w", padx=15)

log_textbox = ctk.CTkTextbox(settings_scroll, height=120, state="disabled", font=ctk.CTkFont(size=11))
log_textbox.pack(pady=5, padx=15, fill="x")

detected_label = ctk.CTkLabel(settings_scroll, text="No Detection Yet", font=ctk.CTkFont(size=14))
detected_label.pack(pady=(20, 5))

# Buttons Frame
btn_frame = ctk.CTkFrame(right_frame, fg_color="transparent")
btn_frame.pack(pady=10, fill="x")

start_btn = ctk.CTkButton(
    btn_frame, text="Start Detection", command=start_detection,
    font=ctk.CTkFont(size=14, weight="bold"), fg_color="#28a745", hover_color="#218838", height=40
)
start_btn.pack(pady=5, padx=20, fill="x")

stop_btn = ctk.CTkButton(
    btn_frame, text="Stop Detection", command=stop_detection,
    font=ctk.CTkFont(size=14, weight="bold"), fg_color="#dc3545", hover_color="#c82333", height=40
)
stop_btn.pack(pady=5, padx=20, fill="x")

# UI Update Loop
def update_gui():
    global latest_frame, running
    if running and latest_frame is not None:
        img = Image.fromarray(latest_frame)
        imgtk = ImageTk.PhotoImage(image=img)
        video_label.imgtk = imgtk
        video_label.configure(image=imgtk, text="")
    elif not running:
        video_label.configure(image="", text="Camera Feed Not Started")
        
    root.after(30, update_gui)

add_log("System UI initialized")
update_gui()
root.mainloop()