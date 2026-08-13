"""
HSV Color Calibration Tool
===========================
Interactive tool for tuning HSV thresholds used to detect colored objects
(e.g. red/green pillars) with a webcam.

Controls:
    R        - switch to RED calibration
    G        - switch to GREEN calibration
    S        - save all calibrations to color_calibration.json
    P        - print current values as Python code
    D        - reset current color to its default values
    L        - reload calibration.json from disk
    ESC / Q  - quit
"""

import argparse
import json
import os
import platform
import sys
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

# ============================================================
# DEFAULTS
# ============================================================

CALIBRATION_FILE = "color_calibration.json"
MIN_CONTOUR_AREA_DEFAULT = 500

DEFAULT_CALIBRATION = {
    "RED": {"H_MIN": 0, "H_MAX": 10, "S_MIN": 100, "S_MAX": 255, "V_MIN": 80, "V_MAX": 255},
    "GREEN": {"H_MIN": 35, "H_MAX": 90, "S_MIN": 70, "S_MAX": 255, "V_MIN": 50, "V_MAX": 255},
}

WINDOW_NAME = "Color Calibration"
MASK_WINDOW = "Mask"


# ============================================================
# ARGUMENT PARSING
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(description="HSV color calibration tool")
    parser.add_argument("--camera", type=int, default=0, help="Camera index (default: 0)")
    parser.add_argument("--width", type=int, default=1280, help="Capture width")
    parser.add_argument("--height", type=int, default=720, help="Capture height")
    parser.add_argument(
        "--config",
        type=str,
        default=CALIBRATION_FILE,
        help="Path to calibration JSON file to load/save",
    )
    return parser.parse_args()


# ============================================================
# CALIBRATION STATE
# ============================================================

@dataclass
class AppState:
    """Holds all mutable state, replacing scattered globals."""
    selected_color: str = "RED"
    mouse_x: int = 0
    mouse_y: int = 0
    current_hsv: list = field(default_factory=lambda: [0, 0, 0])
    latest_hsv_frame: np.ndarray | None = None
    calibration: dict = field(default_factory=lambda: json.loads(json.dumps(DEFAULT_CALIBRATION)))
    min_area: int = MIN_CONTOUR_AREA_DEFAULT


def load_calibration(path: str) -> dict:
    """Load calibration from disk, falling back to defaults on any problem."""
    calibration = json.loads(json.dumps(DEFAULT_CALIBRATION))  # deep copy

    if not os.path.exists(path):
        return calibration

    try:
        with open(path, "r") as f:
            saved = json.load(f)
        for color, values in saved.items():
            if color in calibration and isinstance(values, dict):
                calibration[color].update(values)
        print(f"Loaded existing calibration from {os.path.abspath(path)}")
    except (json.JSONDecodeError, OSError) as e:
        print(f"WARNING: could not read {path} ({e}). Using defaults.")

    return calibration


def save_calibration(state: AppState, path: str):
    state.calibration[state.selected_color] = get_trackbar_values(state)

    try:
        with open(path, "w") as f:
            json.dump(state.calibration, f, indent=4)
    except OSError as e:
        print(f"ERROR: could not save calibration ({e})")
        return

    print()
    print("=" * 60)
    print(f"{state.selected_color} calibration saved!")
    print(f"File: {os.path.abspath(path)}")
    print("=" * 60)


def print_python_values(state: AppState):
    values = get_trackbar_values(state)
    state.calibration[state.selected_color] = values
    color = state.selected_color

    print()
    print("=" * 60)
    print(f"{color} HSV CALIBRATION")
    print("=" * 60)
    print()
    print(f"{color}_LOWER = np.array([{values['H_MIN']}, {values['S_MIN']}, {values['V_MIN']}])")
    print(f"{color}_UPPER = np.array([{values['H_MAX']}, {values['S_MAX']}, {values['V_MAX']}])")
    print()
    print(f"H = {values['H_MIN']} -> {values['H_MAX']}")
    print(f"S = {values['S_MIN']} -> {values['S_MAX']}")
    print(f"V = {values['V_MIN']} -> {values['V_MAX']}")
    print("=" * 60)
    print()


# ============================================================
# MOUSE CALLBACK
# ============================================================

def mouse_callback(event, x, y, flags, state: AppState):
    if event != cv2.EVENT_MOUSEMOVE:
        return

    state.mouse_x, state.mouse_y = x, y

    hsv = state.latest_hsv_frame
    if hsv is not None and 0 <= y < hsv.shape[0] and 0 <= x < hsv.shape[1]:
        pixel = hsv[y, x]
        state.current_hsv = [int(pixel[0]), int(pixel[1]), int(pixel[2])]


# ============================================================
# TRACKBARS
# ============================================================

def _nothing(_):
    pass


TRACKBAR_SPECS = [
    ("H MIN", "H_MIN", 179),
    ("H MAX", "H_MAX", 179),
    ("S MIN", "S_MIN", 255),
    ("S MAX", "S_MAX", 255),
    ("V MIN", "V_MIN", 255),
    ("V MAX", "V_MAX", 255),
]


def create_trackbars(state: AppState):
    cv2.namedWindow(WINDOW_NAME)
    values = state.calibration[state.selected_color]

    for label, key, max_val in TRACKBAR_SPECS:
        cv2.createTrackbar(label, WINDOW_NAME, values[key], max_val, _nothing)

    cv2.createTrackbar("MIN AREA", WINDOW_NAME, state.min_area, 20000, _nothing)


def update_trackbars(state: AppState):
    values = state.calibration[state.selected_color]
    for label, key, _ in TRACKBAR_SPECS:
        cv2.setTrackbarPos(label, WINDOW_NAME, values[key])


def get_trackbar_values(state: AppState) -> dict:
    return {key: cv2.getTrackbarPos(label, WINDOW_NAME) for label, key, _ in TRACKBAR_SPECS}


def get_min_area(state: AppState) -> int:
    # Guard against a stuck-at-zero trackbar making detection unusable.
    return max(1, cv2.getTrackbarPos("MIN AREA", WINDOW_NAME))


# ============================================================
# IMAGE PROCESSING
# ============================================================

def create_mask(hsv: np.ndarray, state: AppState) -> np.ndarray:
    v = get_trackbar_values(state)
    h_min, h_max = v["H_MIN"], v["H_MAX"]
    s_min, s_max = v["S_MIN"], v["S_MAX"]
    v_min, v_max = v["V_MIN"], v["V_MAX"]

    lower = np.array([h_min, s_min, v_min], dtype=np.uint8)
    upper = np.array([h_max, s_max, v_max], dtype=np.uint8)

    # Red wraps around the hue circle (0 and 179 are both "red"), so when
    # H_MIN > H_MAX we treat it as two ranges: [0, H_MAX] and [H_MIN, 179].
    if state.selected_color == "RED" and h_min > h_max:
        mask1 = cv2.inRange(hsv, np.array([0, s_min, v_min], dtype=np.uint8),
                             np.array([h_max, s_max, v_max], dtype=np.uint8))
        mask2 = cv2.inRange(hsv, np.array([h_min, s_min, v_min], dtype=np.uint8),
                             np.array([179, s_max, v_max], dtype=np.uint8))
        return cv2.bitwise_or(mask1, mask2)

    return cv2.inRange(hsv, lower, upper)


def clean_mask(mask: np.ndarray) -> np.ndarray:
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def find_largest_contour(mask: np.ndarray, min_area: int):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, 0

    largest = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest)

    if area < min_area:
        return None, area

    return largest, area


# ============================================================
# DRAWING
# ============================================================

def draw_information(frame, contour, area, state: AppState):
    output = frame.copy()

    cv2.circle(output, (state.mouse_x, state.mouse_y), 5, (255, 255, 255), -1)

    if contour is not None:
        x, y, w, h = cv2.boundingRect(contour)
        cv2.rectangle(output, (x, y), (x + w, y + h), (255, 255, 255), 3)
        cv2.putText(output, f"Area: {int(area)}", (x, max(30, y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(output, f"Width: {w}  Height: {h}", (x, y + h + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    return output


def draw_panel(frame, state: AppState, fps: float):
    values = get_trackbar_values(state)
    panel_height = 190
    panel = np.zeros((panel_height, frame.shape[1], 3), dtype=np.uint8)

    cv2.putText(panel, f"CALIBRATING: {state.selected_color}   FPS: {fps:.1f}",
                (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    cv2.putText(panel,
                f"Mouse HSV: H={state.current_hsv[0]} S={state.current_hsv[1]} V={state.current_hsv[2]}",
                (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.putText(panel, f"H: {values['H_MIN']} - {values['H_MAX']}",
                (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    cv2.putText(panel, f"S: {values['S_MIN']} - {values['S_MAX']}",
                (280, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    cv2.putText(panel, f"V: {values['V_MIN']} - {values['V_MAX']}",
                (540, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    cv2.putText(panel, "R=Red  G=Green  S=Save  P=Print  D=Default  L=Reload  ESC/Q=Exit",
                (20, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    cv2.putText(panel, "Move mouse over the object to inspect its HSV value",
                (20, 170), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    return panel


# ============================================================
# CAMERA
# ============================================================

def open_camera(index: int, width: int, height: int) -> cv2.VideoCapture:
    """Open the camera with a platform-appropriate backend, with fallback."""
    backend = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_ANY

    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened() and backend != cv2.CAP_ANY:
        # Retry with the generic backend in case DSHOW isn't available.
        cap = cv2.VideoCapture(index, cv2.CAP_ANY)

    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    return cap


# ============================================================
# MAIN
# ============================================================

def main():
    args = parse_args()
    state = AppState()
    state.calibration = load_calibration(args.config)

    cap = open_camera(args.camera, args.width, args.height)
    if not cap.isOpened():
        print("ERROR: Could not open camera.")
        print()
        print(f"Tried camera index {args.camera}. Try a different one, e.g.:")
        print(f"  python {os.path.basename(__file__)} --camera 1")
        sys.exit(1)

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.namedWindow(MASK_WINDOW, cv2.WINDOW_NORMAL)
    create_trackbars(state)
    cv2.setMouseCallback(WINDOW_NAME, mouse_callback, state)

    prev_time = time.time()
    fps = 0.0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("ERROR: Could not read frame from camera.")
                break

            frame = cv2.flip(frame, 1)
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            state.latest_hsv_frame = hsv  # used by mouse_callback, no recompute needed

            mask = create_mask(hsv, state)
            clean = clean_mask(mask)
            min_area = get_min_area(state)
            contour, area = find_largest_contour(clean, min_area)

            display = draw_information(frame, contour, area, state)

            now = time.time()
            dt = now - prev_time
            prev_time = now
            if dt > 0:
                fps = (fps * 0.9) + (0.1 * (1.0 / dt))  # smoothed FPS

            panel = draw_panel(display, state, fps)
            display_with_panel = np.vstack((display, panel))

            cv2.imshow(WINDOW_NAME, display_with_panel)
            cv2.imshow(MASK_WINDOW, clean)

            key = cv2.waitKey(1) & 0xFF

            if key in (27, ord("q")):  # ESC or Q
                break

            elif key == ord("r"):
                state.calibration[state.selected_color] = get_trackbar_values(state)
                state.selected_color = "RED"
                update_trackbars(state)
                print("\nSwitched to RED calibration.")

            elif key == ord("g"):
                state.calibration[state.selected_color] = get_trackbar_values(state)
                state.selected_color = "GREEN"
                update_trackbars(state)
                print("\nSwitched to GREEN calibration.")

            elif key == ord("s"):
                save_calibration(state, args.config)

            elif key == ord("p"):
                print_python_values(state)

            elif key == ord("d"):
                state.calibration[state.selected_color] = dict(DEFAULT_CALIBRATION[state.selected_color])
                update_trackbars(state)
                print(f"\n{state.selected_color} reset to default values.")

            elif key == ord("l"):
                state.calibration = load_calibration(args.config)
                update_trackbars(state)
                print("\nCalibration reloaded from disk.")

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()