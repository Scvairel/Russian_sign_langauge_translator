import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import cv2
import numpy as np
import pickle
import time
import urllib.request
from collections import deque, defaultdict
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# ============================================================
#  ФАЙЛЫ
# ============================================================
STATIC_DATA = "russian_signs_data.pkl"
DYNAMIC_DATA = "dynamic_signs_data.pkl"
NEW_DATA = "all_signs_data.pkl"
NEW_MODEL = "all_signs_model.pkl"
MODEL_PATH = "hand_landmarker.task"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"

# ============================================================
#  АЛФАВИТ ПО ПОРЯДКУ
# ============================================================
DYNAMIC_SET = {"Д", "Ё", "З", "Й", "Ц", "Щ", "Ъ", "Ь"}
ALL_LETTERS = list("АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ")
STATIC_LETTERS = [l for l in ALL_LETTERS if l not in DYNAMIC_SET]
DYNAMIC_LETTERS = [l for l in ALL_LETTERS if l in DYNAMIC_SET]

# ============================================================
#  НАСТРОЙКИ
# ============================================================
SEQ_LENGTH = 30

VOTE_WINDOW = 0.5
COOLDOWN_AFTER_WRITE = 0.5

COLOR_BG = (30, 30, 40)
COLOR_PANEL = (50, 50, 65)
COLOR_ACCENT = (0, 200, 255)
COLOR_OK = (0, 220, 100)
COLOR_ERR = (0, 80, 255)
COLOR_TEXT = (240, 240, 240)
COLOR_DIM = (140, 140, 150)
COLOR_MOVE = (200, 100, 255)

WINDOW_W = 1280
WINDOW_H = 720

CAM_X = 20
CAM_Y = 20
CAM_W = 800
CAM_H = 560

PANEL_X = 840
PANEL_Y = 20
PANEL_W = 420
PANEL_H = 680

HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),
    (0,17)
]

# ============================================================
#  МОДЕЛЬ MEDIAPIPE
# ============================================================
if not os.path.exists(MODEL_PATH):
    print("Скачиваю модель hand_landmarker.task (~8 МБ)...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("Готово")

base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.6,
    min_hand_presence_confidence=0.6,
    min_tracking_confidence=0.5,
    running_mode=vision.RunningMode.IMAGE
)
detector = vision.HandLandmarker.create_from_options(options)


# ============================================================
#  ДАННЫЕ
# ============================================================
def static_to_sequence(single_frame):
    return np.tile(single_frame, SEQ_LENGTH)


def migrate_old_data():
    all_data = []
    all_labels = []

    if os.path.exists(STATIC_DATA):
        print(f"📂 Загружаю статичные из {STATIC_DATA}...")
        with open(STATIC_DATA, "rb") as f:
            saved = pickle.load(f)
        for frame, label in zip(saved["data"], saved["labels"]):
            seq = static_to_sequence(frame)
            all_data.append(seq)
            all_labels.append(label)
        print(f"   Загружено {len(saved['data'])} статичных")

    if os.path.exists(DYNAMIC_DATA):
        print(f"📂 Загружаю динамические из {DYNAMIC_DATA}...")
        with open(DYNAMIC_DATA, "rb") as f:
            saved = pickle.load(f)
        for seq, label in zip(saved["data"], saved["labels"]):
            if len(seq) != SEQ_LENGTH * 63:
                seq = np.resize(seq, SEQ_LENGTH * 63)
            all_data.append(np.array(seq))
            all_labels.append(label)
        print(f"   Загружено {len(saved['data'])} динамических")

    return all_data, all_labels


def load_all_data():
    if os.path.exists(NEW_DATA):
        print(f"📂 Загружаю объединённые данные из {NEW_DATA}...")
        with open(NEW_DATA, "rb") as f:
            saved = pickle.load(f)
        return saved["data"], saved["labels"]

    if os.path.exists(STATIC_DATA) or os.path.exists(DYNAMIC_DATA):
        print("🔄 Мигрирую старые данные...")
        data, labels = migrate_old_data()
        if data:
            with open(NEW_DATA, "wb") as f:
                pickle.dump({"data": data, "labels": labels}, f)
            print(f"✅ Сохранено {len(data)} примеров в {NEW_DATA}")
        return data, labels

    return [], []


def load_model():
    if not os.path.exists(NEW_MODEL):
        return None
    with open(NEW_MODEL, "rb") as f:
        return pickle.load(f)


def save_data(data, labels):
    with open(NEW_DATA, "wb") as f:
        pickle.dump({"data": data, "labels": labels}, f)


def save_model(model):
    with open(NEW_MODEL, "wb") as f:
        pickle.dump(model, f)


# ============================================================
#  ГЕОМЕТРИЯ И ОТРИСОВКА
# ============================================================
def extract_landmarks(landmarks):
    wrist = landmarks[0]
    coords = []
    for lm in landmarks:
        coords.extend([lm.x - wrist.x, lm.y - wrist.y, lm.z - wrist.z])
    return np.array(coords)


def draw_skeleton(frame, landmarks):
    h, w, _ = frame.shape
    for lm in landmarks:
        cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 4, (0, 255, 100), -1)
    for a, b in HAND_CONNECTIONS:
        if a < len(landmarks) and b < len(landmarks):
            x1, y1 = int(landmarks[a].x * w), int(landmarks[a].y * h)
            x2, y2 = int(landmarks[b].x * w), int(landmarks[b].y * h)
            cv2.line(frame, (x1, y1), (x2, y2), (255, 200, 0), 2)


def draw_rounded_rect(img, pt1, pt2, color, thickness=-1, radius=10):
    x1, y1 = pt1
    x2, y2 = pt2
    cv2.rectangle(img, (x1 + radius, y1), (x2 - radius, y2), color, thickness)
    cv2.rectangle(img, (x1, y1 + radius), (x2, y2 - radius), color, thickness)
    cv2.circle(img, (x1 + radius, y1 + radius), radius, color, thickness)
    cv2.circle(img, (x2 - radius, y1 + radius), radius, color, thickness)
    cv2.circle(img, (x1 + radius, y2 - radius), radius, color, thickness)
    cv2.circle(img, (x2 - radius, y2 - radius), radius, color, thickness)


def draw_camera_area(img, frame):
    h, w, _ = frame.shape
    scale = min(CAM_W / w, CAM_H / h)
    new_w = int(w * scale)
    new_h = int(h * scale)
    resized = cv2.resize(frame, (new_w, new_h))

    offset_x = CAM_X + (CAM_W - new_w) // 2
    offset_y = CAM_Y + (CAM_H - new_h) // 2

    cv2.rectangle(img, (CAM_X, CAM_Y),
                  (CAM_X + CAM_W, CAM_Y + CAM_H), (20, 20, 30), -1)

    img[offset_y:offset_y + new_h, offset_x:offset_x + new_w] = resized

    cv2.rectangle(img, (CAM_X - 2, CAM_Y - 2),
                  (CAM_X + CAM_W + 2, CAM_Y + CAM_H + 2), COLOR_PANEL, 3)


def draw_panel_bg(img):
    draw_rounded_rect(img, (PANEL_X, PANEL_Y),
                      (PANEL_X + PANEL_W, PANEL_Y + PANEL_H),
                      COLOR_PANEL, -1, 15)


def draw_top_status(img, mode, active):
    x = PANEL_X + 20
    y = PANEL_Y + 30

    modes = {
        "collect": ("СБОР ДАННЫХ", COLOR_ACCENT),
        "train": ("ОБУЧЕНИЕ", (200, 100, 255)),
        "recognize": ("РАСПОЗНАВАНИЕ", COLOR_OK),
    }
    mode_name, mode_color = modes.get(mode, ("НЕИЗВЕСТНО", COLOR_DIM))

    cv2.putText(img, mode_name, (x, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, mode_color, 2)

    if active:
        cv2.circle(img, (PANEL_X + PANEL_W - 40, y - 10), 12, COLOR_OK, -1)
        cv2.circle(img, (PANEL_X + PANEL_W - 40, y - 10), 12, COLOR_TEXT, 2)
    else:
        cv2.circle(img, (PANEL_X + PANEL_W - 40, y - 10), 12, COLOR_ERR, -1)
        cv2.circle(img, (PANEL_X + PANEL_W - 40, y - 10), 12, COLOR_TEXT, 2)


def draw_collect_panel(img, letter, samples_count, total_samples,
                       is_dynamic, recording, record_progress):
    x = PANEL_X + 20
    y = PANEL_Y + 80

    letter_color = COLOR_MOVE if is_dynamic else COLOR_ACCENT

    cv2.putText(img, "Выбранная буква:", (x, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_DIM, 1)
    y += 55

    if letter:
        cv2.putText(img, letter, (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 3.0, letter_color, 6)
        type_text = "ДВИЖЕНИЕ" if is_dynamic else "ПОЗА"
        cv2.putText(img, type_text, (x + 130, y - 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, letter_color, 2)
        count = samples_count.get(letter, 0)
        color = COLOR_OK if count >= 10 else COLOR_ERR
        cv2.putText(img, f"{count} примеров", (x + 130, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    else:
        cv2.putText(img, "--", (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 3.0, COLOR_DIM, 6)

    y += 20
    cv2.putText(img, "Все буквы:", (x, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_DIM, 1)
    y += 25

    cols = 6
    cell_w = (PANEL_W - 40) // cols
    cell_h = 32

    for i, l in enumerate(ALL_LETTERS):
        col = i % cols
        row = i // cols
        cx = x + col * cell_w
        cy = y + row * cell_h

        count = samples_count.get(l, 0)
        is_selected = (l == letter)
        is_dyn = l in DYNAMIC_SET
        accent = COLOR_MOVE if is_dyn else COLOR_ACCENT

        if is_selected:
            cv2.rectangle(img, (cx - 2, cy - 2),
                          (cx + cell_w - 4, cy + cell_h - 4),
                          accent, -1)
            lcolor = (0, 0, 0)
            ccolor = (0, 0, 0)
        else:
            if count >= 10:
                lcolor = COLOR_OK
            elif count > 0:
                lcolor = accent
            else:
                lcolor = (80, 80, 90)
            ccolor = lcolor
            cv2.rectangle(img, (cx, cy), (cx + cell_w - 6, cy + cell_h - 6),
                          (40, 40, 50), -1)

        cv2.putText(img, l, (cx + 8, cy + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, lcolor, 2)
        cv2.putText(img, str(count), (cx + cell_w - 22, cy + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, ccolor, 1)

    rows_used = (len(ALL_LETTERS) + cols - 1) // cols
    y += rows_used * cell_h + 15

    cv2.putText(img, f"Всего: {total_samples}", (x, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_DIM, 1)
    y += 30

    if recording:
        cv2.putText(img, "ЗАПИСЬ...", (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_ERR, 2)
        y += 25
        bar_w = PANEL_W - 40
        bar_h = 20
        cv2.rectangle(img, (x, y), (x + bar_w, y + bar_h),
                      (60, 60, 75), -1)
        cv2.rectangle(img, (x, y),
                      (x + int(bar_w * record_progress), y + bar_h),
                      COLOR_ERR, -1)
    else:
        hint = "SPACE — записать движение" if is_dynamic else "SPACE — сохранить позу"
        cv2.putText(img, hint, (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, letter_color, 2)


def draw_train_panel(img, data, labels):
    x = PANEL_X + 20
    y = PANEL_Y + 80

    cv2.putText(img, "Данные для обучения:", (x, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_DIM, 1)
    y += 35

    if len(data) == 0:
        cv2.putText(img, "Нет данных", (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLOR_ERR, 2)
        return

    unique = sorted(set(labels))
    cv2.putText(img, f"Всего примеров: {len(data)}", (x, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_TEXT, 2)
    y += 30
    cv2.putText(img, f"Уникальных букв: {len(unique)}", (x, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_TEXT, 2)
    y += 35

    # Сетка в 3 колонки — все буквы помещаются
    cols = 3
    cell_w = (PANEL_W - 40) // cols
    cell_h = 26

    for i, l in enumerate(unique):
        col = i % cols
        row = i // cols
        cx = x + col * cell_w
        cy = y + row * cell_h

        count = labels.count(l)
        color = COLOR_OK if count >= 5 else COLOR_ERR
        cv2.putText(img, f"{l}: {count}", (cx, cy + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)

    rows_used = (len(unique) + cols - 1) // cols
    y += rows_used * cell_h + 25

    if y < PANEL_Y + PANEL_H - 120:
        cv2.putText(img, "ENTER — обучить", (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_ACCENT, 2)


def draw_recognize_panel(img, model, current_text, predicted, confidence,
                         vote_scores, vote_elapsed, hand_present):
    x = PANEL_X + 20
    y = PANEL_Y + 80

    if model is None:
        cv2.putText(img, "Модель не обучена", (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_ERR, 2)
        y += 40
        cv2.putText(img, "Обучи модель сначала", (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_DIM, 1)
        return

    cv2.putText(img, "Распознано:", (x, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_DIM, 1)
    y += 55

    if predicted:
        cv2.putText(img, predicted, (x + 20, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 3.8, COLOR_OK, 8)
        color = COLOR_OK if confidence >= 0.5 else COLOR_ACCENT
        cv2.putText(img, f"{confidence:.0%}", (x + 180, y - 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
    else:
        cv2.putText(img, "?", (x + 20, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 3.8, COLOR_DIM, 8)

    y += 20

    cv2.putText(img, "Голосование:", (x, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_DIM, 1)
    y += 22

    bar_w = PANEL_W - 40
    bar_h = 14
    cv2.rectangle(img, (x, y), (x + bar_w, y + bar_h),
                  (60, 60, 75), -1)

    progress = min(vote_elapsed / VOTE_WINDOW, 1.0)
    color = COLOR_ACCENT if hand_present else COLOR_DIM
    cv2.rectangle(img, (x, y), (x + int(bar_w * progress), y + bar_h),
                  color, -1)

    status = "АКТИВНО" if hand_present else "ЗАМОРОЖЕНО"
    status_color = COLOR_OK if hand_present else COLOR_DIM
    cv2.putText(img, status, (x + bar_w - 130, y - 3),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, status_color, 1)

    y += 30

    cv2.putText(img, f"Топ за {VOTE_WINDOW} сек:", (x, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_DIM, 1)
    y += 25

    if vote_scores:
        sorted_votes = sorted(vote_scores.items(), key=lambda x: -x[1])[:5]
        max_score = sorted_votes[0][1] if sorted_votes else 1

        for letter, score in sorted_votes:
            bw = PANEL_W - 40
            bh = 22
            cv2.rectangle(img, (x, y), (x + bw, y + bh), (40, 40, 50), -1)
            fill = int(bw * (score / max_score))
            cv2.rectangle(img, (x, y), (x + fill, y + bh), COLOR_ACCENT, -1)
            cv2.putText(img, f"{letter}", (x + 10, y + 17),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
            cv2.putText(img, f"{score:.0%}", (x + bw - 80, y + 17),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)
            y += bh + 4
    else:
        cv2.putText(img, "(пусто)", (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_DIM, 1)

    y += 20

    cv2.putText(img, "Текст:", (x, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_DIM, 1)
    y += 30

    max_chars = 14
    lines = []
    for i in range(0, len(current_text), max_chars):
        lines.append(current_text[i:i + max_chars])

    if not lines:
        cv2.putText(img, "(пусто)", (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_DIM, 2)
    else:
        for line in lines[-4:]:
            cv2.putText(img, line, (x, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, COLOR_TEXT, 2)
            y += 32


def draw_hints(img, mode):
    x = PANEL_X + 20
    y = PANEL_Y + PANEL_H - 70

    cv2.line(img, (x, y - 10), (PANEL_X + PANEL_W - 20, y - 10),
             (70, 70, 85), 1)

    hints = {
        "collect": ["1-3: режимы  |  ESC: выход",
                    "A/D: буква  |  SPACE: сохранить"],
        "train": ["1-3: режимы  |  ESC: выход",
                  "ENTER: обучить модель"],
        "recognize": ["1-3: режимы  |  ESC: выход",
                      "C: очистить  |  BKSP: удалить"],
    }

    for i, h in enumerate(hints.get(mode, [])):
        cv2.putText(img, h, (x, y + i * 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, COLOR_DIM, 1)


# ============================================================
#  ГЛАВНЫЙ ЦИКЛ
# ============================================================
def main():
    data, labels = load_all_data()

    samples_count = {}
    for lbl in labels:
        samples_count[lbl] = samples_count.get(lbl, 0) + 1

    if data:
        print(f"\n📊 Итого: {len(data)} примеров, "
              f"{len(set(labels))} букв\n")

    model = load_model()

    mode = "collect"
    current_letter = ALL_LETTERS[0]
    current_text = ""
    predicted_letter = None
    confidence = 0.0

    recording = False
    record_buffer = []

    frame_buffer = deque(maxlen=SEQ_LENGTH)

    vote_start_time = None
    vote_scores = defaultdict(float)
    last_write_time = 0.0

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Камера не открылась")
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 800)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 600)

    cv2.namedWindow("Сурдопереводчик", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Сурдопереводчик", WINDOW_W, WINDOW_H)

    save_flash = 0

    print("=" * 60)
    print("  СУРДОПЕРЕВОДЧИК — ГОЛОСОВАНИЕ ПО РУКЕ")
    print("=" * 60)
    print(f"Окно {VOTE_WINDOW} сек запускается ТОЛЬКО когда рука в кадре")
    print("Убрал руку — окно и накопление сбрасываются.")
    print("Режимы: 1 = сбор, 2 = обучение, 3 = распознавание")
    print("ESC — выход\n")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        results = detector.detect(mp_image)

        landmarks_data = None
        hand_found = False

        if results.hand_landmarks:
            hand_found = True
            for hand_landmarks in results.hand_landmarks:
                draw_skeleton(frame, hand_landmarks)
                landmarks_data = extract_landmarks(hand_landmarks)

        now = time.time()

        # ===== ЗАПИСЬ ДИНАМИКИ =====
        if recording:
            if landmarks_data is not None:
                record_buffer.append(landmarks_data)
            else:
                recording = False
                record_buffer = []
                print("Запись отменена — рука пропала")

            if recording and len(record_buffer) >= SEQ_LENGTH:
                sequence = np.concatenate(record_buffer[:SEQ_LENGTH])
                data.append(sequence)
                labels.append(current_letter)
                samples_count[current_letter] = \
                    samples_count.get(current_letter, 0) + 1
                save_data(data, labels)
                save_flash = 15
                print(f"Записано: {current_letter} "
                      f"({samples_count[current_letter]})")
                recording = False
                record_buffer = []

        # ===== РАСПОЗНАВАНИЕ =====
        predicted_letter = None
        confidence = 0.0

        if mode == "recognize" and model is not None and landmarks_data is not None:
            frame_buffer.append(landmarks_data)

            if len(frame_buffer) == SEQ_LENGTH:
                try:
                    sequence = np.concatenate(frame_buffer)
                    pred = model.predict([sequence])[0]
                    proba = model.predict_proba([sequence])[0]
                    confidence = max(proba)
                    predicted_letter = pred

                    classes = model.classes_
                    for cls, prob in zip(classes, proba):
                        vote_scores[cls] += prob

                except Exception:
                    pass

        # ===== ЛОГИКА ОКНА ГОЛОСОВАНИЯ =====
        # ВАЖНО: голосование идёт ТОЛЬКО пока рука в кадре.
        # Если рука пропала — сбрасываем всё, чтобы не тянуть прошлый знак.
        vote_elapsed = 0.0

        if mode == "recognize":
            if hand_found:
                if vote_start_time is None:
                    vote_start_time = now
                    vote_scores = defaultdict(float)
                    frame_buffer.clear()
                    print("▶ Окно голосования запущено (рука в кадре)")

                vote_elapsed = now - vote_start_time

                if vote_elapsed >= VOTE_WINDOW:
                    if vote_scores and now - last_write_time >= COOLDOWN_AFTER_WRITE:
                        best_letter = max(vote_scores.items(),
                                          key=lambda x: x[1])
                        current_text += best_letter[0]
                        print(f"ГОЛОСОВАНИЕ → {best_letter[0]} "
                              f"(сумма: {best_letter[1]:.2f}) → {current_text}")
                        last_write_time = now

                    # сбрасываем окно для следующего знака
                    vote_scores = defaultdict(float)
                    vote_start_time = now
            else:
                # рука пропала — полностью сбрасываем голосование и буфер
                if vote_start_time is not None or vote_scores:
                    print("⏹ Рука пропала — голосование и буфер сброшены")
                vote_start_time = None
                vote_scores = defaultdict(float)
                frame_buffer.clear()
                vote_elapsed = 0.0

        # ===== ОТРИСОВКА =====
        canvas = np.zeros((WINDOW_H, WINDOW_W, 3), dtype=np.uint8)
        canvas[:] = COLOR_BG

        draw_camera_area(canvas, frame)
        draw_panel_bg(canvas)
        draw_top_status(canvas, mode, hand_found)

        is_dynamic = current_letter in DYNAMIC_SET
        rec_progress = len(record_buffer) / SEQ_LENGTH if recording else 0.0

        if mode == "collect":
            draw_collect_panel(canvas, current_letter, samples_count,
                               len(data), is_dynamic, recording, rec_progress)
        elif mode == "train":
            draw_train_panel(canvas, data, labels)
        elif mode == "recognize":
            draw_recognize_panel(canvas, model, current_text,
                                 predicted_letter, confidence,
                                 dict(vote_scores), vote_elapsed, hand_found)

        draw_hints(canvas, mode)

        if save_flash > 0:
            overlay = canvas.copy()
            cv2.rectangle(overlay, (CAM_X, CAM_Y),
                          (CAM_X + CAM_W, CAM_Y + CAM_H),
                          (0, 200, 0), -1)
            canvas = cv2.addWeighted(overlay, 0.3, canvas, 0.7, 0)
            cv2.putText(canvas, "СОХРАНЕНО",
                        (CAM_X + CAM_W // 2 - 150, CAM_Y + CAM_H // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.8, (0, 255, 0), 4)
            save_flash -= 1

        if recording:
            cv2.circle(canvas, (CAM_X + 40, CAM_Y + 40), 15, COLOR_ERR, -1)
            cv2.putText(canvas, "REC",
                        (CAM_X + 65, CAM_Y + 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLOR_ERR, 2)

        if mode == "recognize":
            bar_x = CAM_X + 100
            bar_y = CAM_Y + CAM_H - 30
            bar_w = CAM_W - 200
            bar_h = 14
            cv2.rectangle(canvas, (bar_x, bar_y),
                          (bar_x + bar_w, bar_y + bar_h), (60, 60, 75), -1)

            if vote_start_time is not None and hand_found:
                progress = min(vote_elapsed / VOTE_WINDOW, 1.0)
                color = COLOR_ACCENT if hand_found else COLOR_DIM
                cv2.rectangle(canvas, (bar_x, bar_y),
                              (bar_x + int(bar_w * progress), bar_y + bar_h),
                              color, -1)

            label = "окно голосования" if hand_found else "покажи руку"
            cv2.putText(canvas, label,
                        (bar_x, bar_y - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        COLOR_ACCENT if hand_found else COLOR_DIM, 1)

        if not hand_found and mode in ("collect", "recognize"):
            cv2.putText(canvas, "Покажи руку в кадр",
                        (CAM_X + CAM_W // 2 - 180, CAM_Y + CAM_H // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 100, 255), 3)

        cv2.imshow("Сурдопереводчик", canvas)

        key = cv2.waitKey(1) & 0xFF

        if key == 27:
            break
        elif key == ord('1'):
            mode = "collect"
            vote_scores = defaultdict(float)
            vote_start_time = None
            frame_buffer.clear()
            print("Режим: СБОР")
        elif key == ord('2'):
            mode = "train"
            frame_buffer.clear()
            print("Режим: ОБУЧЕНИЕ")
        elif key == ord('3'):
            mode = "recognize"
            vote_scores = defaultdict(float)
            vote_start_time = None
            frame_buffer.clear()
            print("Режим: РАСПОЗНАВАНИЕ")

        elif mode == "collect":
            if key == 32:
                is_dyn = current_letter in DYNAMIC_SET
                if is_dyn:
                    if recording:
                        print("Уже идёт запись!")
                    elif landmarks_data is None:
                        print("Покажи руку!")
                    else:
                        recording = True
                        record_buffer = [landmarks_data]
                        print(f"Запись для {current_letter}...")
                else:
                    if landmarks_data is not None:
                        seq = static_to_sequence(landmarks_data)
                        data.append(seq)
                        labels.append(current_letter)
                        samples_count[current_letter] = \
                            samples_count.get(current_letter, 0) + 1
                        save_data(data, labels)
                        save_flash = 10
                        print(f"Сохранено: {current_letter} "
                              f"({samples_count[current_letter]})")
                    else:
                        print("Покажи руку!")

            elif key in (ord('a'), ord('A'), ord('ф'), ord('Ф')):
                idx = ALL_LETTERS.index(current_letter)
                current_letter = ALL_LETTERS[(idx - 1) % len(ALL_LETTERS)]
                print(f"Буква: {current_letter}")

            elif key in (ord('d'), ord('D'), ord('в'), ord('В')):
                idx = ALL_LETTERS.index(current_letter)
                current_letter = ALL_LETTERS[(idx + 1) % len(ALL_LETTERS)]
                print(f"Буква: {current_letter}")

        elif mode == "train":
            if key == 13:
                if len(data) < 20:
                    print("Мало данных!")
                else:
                    unique, counts = np.unique(labels, return_counts=True)
                    if min(counts) < 2:
                        print("Мало примеров для некоторых букв")
                    else:
                        print("Обучаю...")
                        X_train, X_test, y_train, y_test = train_test_split(
                            np.array(data), np.array(labels),
                            test_size=0.2, random_state=42,
                            stratify=labels
                        )
                        m = RandomForestClassifier(n_estimators=200,
                                                   random_state=42)
                        m.fit(X_train, y_train)
                        acc = m.score(X_test, y_test)
                        print(f"Точность: {acc:.2%}")
                        save_model(m)
                        model = m
                        print("Модель сохранена")

        elif mode == "recognize":
            if key == 8:
                if current_text:
                    current_text = current_text[:-1]
                    print(f"Удалено → {current_text}")
            elif key in (ord('c'), ord('C'), ord('с'), ord('С')):
                current_text = ""
                vote_scores = defaultdict(float)
                vote_start_time = None
                frame_buffer.clear()
                print("Текст очищен")

    cap.release()
    cv2.destroyAllWindows()
    detector.close()
    print(f"\nИтоговый текст: {current_text}")
    print("До встречи!")


if __name__ == "__main__":
    main()