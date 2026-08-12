

import cv2
import numpy as np



# SETTINGS


FRAME_WIDTH = 640
FRAME_HEIGHT = 480

CONFIRMATION_FRAMES = 3


# =========================================================
# COLOR RANGES
# =========================================================

RED_RANGES = [
    (
        np.array([0, 90, 50]),
        np.array([10, 255, 255])
    ),
    (
        np.array([170, 90, 50]),
        np.array([180, 255, 255])
    )
]

GREEN_RANGE = (
    np.array([35, 80, 50]),
    np.array([85, 255, 255])
)


# =========================================================
# PILLAR FILTERS
# =========================================================

MIN_AREA = 250
MIN_WIDTH = 10
MIN_HEIGHT = 20
MAX_WIDTH = 300

MIN_ASPECT = 1.25
MAX_ASPECT = 4.5

MIN_RECTANGULARITY = 0.40
MIN_SOLIDITY = 0.75


# Close pillar filters
CLOSE_MIN_AREA = 1500
CLOSE_MIN_WIDTH = 35
CLOSE_MIN_HEIGHT = 60
CLOSE_MIN_RECTANGULARITY = 0.30
CLOSE_MIN_SOLIDITY = 0.65


# =========================================================
# MORPHOLOGY KERNELS
# =========================================================

CLOSE_KERNEL = np.ones(
    (5, 5),
    np.uint8
)

OPEN_KERNEL = np.ones(
    (3, 3),
    np.uint8
)


# =========================================================
# CREATE COLOR MASK
# =========================================================

def create_mask(hsv, color):

    if color == "RED":

        mask1 = cv2.inRange(
            hsv,
            RED_RANGES[0][0],
            RED_RANGES[0][1]
        )

        mask2 = cv2.inRange(
            hsv,
            RED_RANGES[1][0],
            RED_RANGES[1][1]
        )

        mask = cv2.bitwise_or(
            mask1,
            mask2
        )

    else:

        mask = cv2.inRange(
            hsv,
            GREEN_RANGE[0],
            GREEN_RANGE[1]
        )


    # Clean the mask.

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        CLOSE_KERNEL
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        OPEN_KERNEL
    )

    return mask


# =========================================================
# CHECK IF CONTOUR IS A PILLAR
# =========================================================

def analyze_contour(contour, frame_height):

    area = cv2.contourArea(contour)

    if area < MIN_AREA:
        return None


    # -----------------------------------------------------
    # BOUNDING BOX
    # -----------------------------------------------------

    x, y, w, h = cv2.boundingRect(contour)


    if w < MIN_WIDTH or h < MIN_HEIGHT:
        return None


    # -----------------------------------------------------
    # RECTANGULARITY
    # -----------------------------------------------------

    rectangle_area = w * h

    rectangularity = (
        area / rectangle_area
    )


    # -----------------------------------------------------
    # SOLIDITY
    # -----------------------------------------------------

    hull = cv2.convexHull(contour)

    hull_area = cv2.contourArea(hull)

    if hull_area == 0:
        return None


    solidity = (
        area / hull_area
    )


    # -----------------------------------------------------
    # VERY CLOSE PILLAR
    # -----------------------------------------------------

    reaches_bottom = (
        y + h >= frame_height - 5
    )


    if reaches_bottom:

        # The bottom of the pillar is outside
        # the camera image, so do NOT use aspect ratio.

        if area < CLOSE_MIN_AREA:
            return None

        if w < CLOSE_MIN_WIDTH:
            return None

        if h < CLOSE_MIN_HEIGHT:
            return None

        if rectangularity < CLOSE_MIN_RECTANGULARITY:
            return None

        if solidity < CLOSE_MIN_SOLIDITY:
            return None

        return {
            "x": x,
            "y": y,
            "w": w,
            "h": h,
            "area": area,
            "close": True
        }


    # -----------------------------------------------------
    # NORMAL DISTANCE PILLAR
    # -----------------------------------------------------

    if w > MAX_WIDTH:
        return None


    aspect = h / float(w)


    if not (
        MIN_ASPECT <= aspect <= MAX_ASPECT
    ):
        return None


    if rectangularity < MIN_RECTANGULARITY:
        return None


    if solidity < MIN_SOLIDITY:
        return None


    return {
        "x": x,
        "y": y,
        "w": w,
        "h": h,
        "area": area,
        "close": False
    }


# =========================================================
# FIND PILLARS OF ONE COLOR
# =========================================================

def find_pillars(mask, color, frame_height):

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )


    pillars = []


    for contour in contours:

        pillar = analyze_contour(
            contour,
            frame_height
        )


        if pillar is not None:

            pillar["color"] = color

            pillars.append(
                pillar
            )


    return pillars


# =========================================================
# FIND CLOSEST PILLAR
# =========================================================

def get_closest_pillar(pillars, frame_height):

    if not pillars:
        return None


    closest = None
    closest_distance = float("inf")


    for pillar in pillars:

        bottom = (
            pillar["y"] +
            pillar["h"]
        )


        # If it touches the bottom,
        # it is the closest possible pillar.

        if bottom >= frame_height - 5:

            distance = 0

        else:

            distance = (
                frame_height - bottom
            )


        if distance < closest_distance:

            closest_distance = distance
            closest = pillar


    return closest


# =========================================================
# CALCULATE DIRECTION + INTENSITY
# =========================================================

def calculate_decision(
    pillar,
    frame_width
):

    x = pillar["x"]
    w = pillar["w"]


    # Center of bounding box.

    center_x = x + (
        w / 2
    )


    # Position on screen:
    #
    # 0   = far left
    # 50  = center
    # 100 = far right

    position = (
        center_x /
        frame_width
    ) * 100


    position = max(
        0,
        min(
            100,
            position
        )
    )


    # -----------------------------------------------------
    # RED
    # -----------------------------------------------------

    if pillar["color"] == "RED":

        direction = "RIGHT"

        intensity = position

        color = (
            0,
            0,
            255
        )


    # -----------------------------------------------------
    # GREEN
    # -----------------------------------------------------

    else:

        direction = "LEFT"

        intensity = (
            100 - position
        )

        color = (
            0,
            255,
            0
        )


    return (
        direction,
        int(round(intensity)),
        color
    )


# =========================================================
# DRAW SELECTED PILLAR
# =========================================================

def draw_pillar(
    frame,
    pillar,
    direction,
    intensity,
    color,
    confirmation
):

    x = pillar["x"]
    y = pillar["y"]
    w = pillar["w"]
    h = pillar["h"]


    # -----------------------------------------------------
    # Bounding box
    # -----------------------------------------------------

    cv2.rectangle(
        frame,
        (x, y),
        (x + w, y + h),
        color,
        3
    )


    # -----------------------------------------------------
    # Center point
    # -----------------------------------------------------

    center_x = int(
        x + w / 2
    )

    center_y = int(
        y + h / 2
    )


    cv2.circle(
        frame,
        (
            center_x,
            center_y
        ),
        5,
        color,
        -1
    )


    # -----------------------------------------------------
    # Color
    # -----------------------------------------------------

    cv2.putText(
        frame,
        pillar["color"],
        (
            x,
            max(25, y - 50)
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        color,
        2
    )


    # -----------------------------------------------------
    # Direction + intensity
    # -----------------------------------------------------

    cv2.putText(
        frame,
        f"{direction} {intensity}",
        (
            x,
            max(25, y - 25)
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )


    # -----------------------------------------------------
    # Close warning
    # -----------------------------------------------------

    if pillar["close"]:

        cv2.putText(
            frame,
            "VERY CLOSE",
            (
                x,
                min(
                    frame.shape[0] - 10,
                    y + h + 25
                )
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2
        )


    # -----------------------------------------------------
    # Confirmation
    # -----------------------------------------------------

    cv2.putText(
        frame,
        f"Confirm: "
        f"{confirmation}/"
        f"{CONFIRMATION_FRAMES}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )


# =========================================================
# MAIN DETECTION FUNCTION
# =========================================================

def detect_color_direction(cap):

    detected_color = None

    confirmation = 0

    intensity_history = []


    while True:

        # =================================================
        # READ FRAME
        # =================================================

        ret, frame = cap.read()

        if not ret:
            continue


        frame_height, frame_width = (
            frame.shape[:2]
        )


        # =================================================
        # HSV
        # =================================================

        hsv = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2HSV
        )


        # =================================================
        # COLOR MASKS
        # =================================================

        red_mask = create_mask(
            hsv,
            "RED"
        )

        green_mask = create_mask(
            hsv,
            "GREEN"
        )


        # =================================================
        # FIND CANDIDATES
        # =================================================

        red_pillars = find_pillars(
            red_mask,
            "RED",
            frame_height
        )

        green_pillars = find_pillars(
            green_mask,
            "GREEN",
            frame_height
        )


        candidates = (
            red_pillars +
            green_pillars
        )


        # =================================================
        # DRAW NON-SELECTED PILLARS
        # =================================================

        for pillar in candidates:

            if pillar["color"] == "RED":

                color = (
                    0,
                    0,
                    255
                )

            else:

                color = (
                    0,
                    255,
                    0
                )


            x = pillar["x"]
            y = pillar["y"]
            w = pillar["w"]
            h = pillar["h"]


            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                color,
                1
            )


        # =================================================
        # SELECT CLOSEST
        # =================================================

        pillar = get_closest_pillar(
            candidates,
            frame_height
        )


        # =================================================
        # NOTHING DETECTED
        # =================================================

        if pillar is None:

            detected_color = None

            confirmation = 0

            intensity_history.clear()


            cv2.putText(
                frame,
                "SEARCHING...",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )


        # =================================================
        # PILLAR DETECTED
        # =================================================

        else:

            current_color = (
                pillar["color"]
            )


            direction, intensity, color = (
                calculate_decision(
                    pillar,
                    frame_width
                )
            )


            # =================================================
            # CONFIRM SAME OBJECT
            # =================================================

            if current_color == detected_color:

                confirmation += 1

                intensity_history.append(
                    intensity
                )

            else:

                detected_color = (
                    current_color
                )

                confirmation = 1

                intensity_history = [
                    intensity
                ]


            # Keep only the latest 5 values.

            if len(intensity_history) > 5:

                intensity_history.pop(0)


            # =================================================
            # DRAW SELECTED
            # =================================================

            draw_pillar(
                frame,
                pillar,
                direction,
                intensity,
                color,
                confirmation
            )


            # =================================================
            # CONFIRMED DECISION
            # =================================================

            if confirmation >= CONFIRMATION_FRAMES:

                final_intensity = int(
                    round(
                        sum(
                            intensity_history
                        )
                        /
                        len(
                            intensity_history
                        )
                    )
                )


                cv2.putText(
                    frame,
                    "CONFIRMED",
                    (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    color,
                    2
                )


                cv2.imshow(
                    "Autonomous Car Camera",
                    frame
                )

                cv2.waitKey(1)


                return (
                    direction,
                    final_intensity
                )


        # =================================================
        # SHOW CAMERA
        # =================================================

        cv2.imshow(
            "Autonomous Car Camera",
            frame
        )


        # =================================================
        # QUIT
        # =================================================

        if (
            cv2.waitKey(1) & 0xFF
            == ord("q")
        ):

            return (
                "QUIT",
                0
            )


# =========================================================
# START CAMERA
# =========================================================

cap = cv2.VideoCapture(
    0,
    cv2.CAP_DSHOW
)


# =========================================================
# CAMERA CONFIGURATION
# =========================================================

cap.set(
    cv2.CAP_PROP_FRAME_WIDTH,
    FRAME_WIDTH
)

cap.set(
    cv2.CAP_PROP_FRAME_HEIGHT,
    FRAME_HEIGHT
)

cap.set(
    cv2.CAP_PROP_BUFFERSIZE,
    1
)


# =========================================================
# CHECK CAMERA
# =========================================================

if not cap.isOpened():

    print(
        "ERROR: Could not open camera."
    )

    exit()


print()
print("========================================")
print(" AUTONOMOUS CAR COLOR DETECTION")
print("========================================")
print()
print("Resolution : 640 x 480")
print("Color      : RED / GREEN")
print("Filtering  : ON")
print("Close mode : ON")
print("Nearest    : ON")
print("Intensity  : ON")
print()
print("Press Q to quit.")
print()


# =========================================================
# CONTINUOUS OPERATION
# =========================================================

while True:

    direction, intensity = (
        detect_color_direction(cap)
    )


    if direction == "RIGHT":

        print(
            f"RIGHT | "
            f"Intensity: {intensity}"
        )


    elif direction == "LEFT":

        print(
            f"LEFT | "
            f"Intensity: {intensity}"
        )


    elif direction == "QUIT":

        break


# =========================================================
# CLEANUP
# =========================================================

cap.release()

cv2.destroyAllWindows()

print()
print("Program stopped.")
