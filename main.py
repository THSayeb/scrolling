import cv2
import numpy as np
import math
import pyautogui
import time

# ─── Configuration ────────────────────────────────────────────────────────────
SCROLL_SPEED   = 300      # Pixels to scroll per trigger
SCROLL_DELAY   = 0.8      # Minimum seconds between scroll events
ROI_TOP_LEFT   = (100, 100)
ROI_BOT_RIGHT  = (400, 400)
MIN_CONTOUR_AREA = 5000   # Ignore tiny noise contours
# ──────────────────────────────────────────────────────────────────────────────


def calculate_angle(start, end, far):
    """
    Use the Law of Cosines to find the angle at the 'far' vertex
    of the triangle formed by three convexity-defect points.
    A small angle (< 90°) indicates a gap between two fingers.
    """
    a = math.hypot(end[0] - start[0], end[1] - start[1])   # opposite side
    b = math.hypot(far[0] - start[0], far[1] - start[1])   # side from far→start
    c = math.hypot(end[0] - far[0],   end[1] - far[1])     # side from far→end

    # Clamp to [-1, 1] to guard against floating-point errors in acos
    cos_angle = (b**2 + c**2 - a**2) / (2 * b * c + 1e-6)
    cos_angle = max(-1.0, min(1.0, cos_angle))
    angle_deg = math.degrees(math.acos(cos_angle))
    return angle_deg


def count_fingers(defects, contour):
    """
    Count inter-finger valleys whose angle < 90°.
    Returns the number of such defects (0 = fist, 4 = open palm).
    Also returns a list of valley points for drawing.
    """
    valleys = []
    if defects is None:
        return 0, valleys

    for i in range(defects.shape[0]):
        s, e, f, d = defects[i, 0]

        # Skip very shallow defects (noise)
        if d / 256.0 < 10:
            continue

        start = tuple(contour[s][0])
        end   = tuple(contour[e][0])
        far   = tuple(contour[f][0])

        angle = calculate_angle(start, end, far)
        if angle <= 90:
            valleys.append(far)

    return len(valleys), valleys


def get_skin_mask(roi):
    """
    Build a binary hand mask using:
      1. YCrCb skin-colour range  (robust under varied lighting)
      2. HSV skin-colour range
    The intersection of both masks reduces false positives.
    """
    ycrcb = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)
    hsv   = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    # YCrCb skin range
    lower_ycrcb = np.array([0,  133, 77],  dtype=np.uint8)
    upper_ycrcb = np.array([255, 173, 127], dtype=np.uint8)
    mask_ycrcb  = cv2.inRange(ycrcb, lower_ycrcb, upper_ycrcb)

    # HSV skin range
    lower_hsv = np.array([0,  15,  60],  dtype=np.uint8)
    upper_hsv = np.array([20, 170, 255], dtype=np.uint8)
    mask_hsv  = cv2.inRange(hsv, lower_hsv, upper_hsv)

    # Combine
    mask = cv2.bitwise_and(mask_ycrcb, mask_hsv)

    # Morphological cleanup: remove noise, fill holes
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask   = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel, iterations=2)
    mask   = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask   = cv2.dilate(mask, kernel, iterations=1)

    return mask


def draw_ui(frame, gesture, count_defects, fps):
    """Overlay status text and legend onto the frame."""
    h, w = frame.shape[:2]

    # Semi-transparent dark banner at the top
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 70), (30, 30, 30), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    # FPS counter
    cv2.putText(frame, f"FPS: {fps:.1f}", (w - 130, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)

    # Gesture label
    if gesture == "scroll_up":
        label = "Open Palm  →  SCROLL UP ▲"
        color = (0, 230, 0)
    elif gesture == "scroll_down":
        label = "Fist  →  SCROLL DOWN ▼"
        color = (0, 80, 255)
    else:
        label = f"Valleys: {count_defects}  |  No Gesture"
        color = (200, 200, 0)

    cv2.putText(frame, label, (15, 45),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, color, 2)

    # ROI border
    cv2.rectangle(frame, ROI_TOP_LEFT, ROI_BOT_RIGHT, (0, 255, 100), 2)
    cv2.putText(frame, "Hand ROI", (ROI_TOP_LEFT[0], ROI_TOP_LEFT[1] - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 100), 1)

    # Bottom legend
    cv2.putText(frame, "Q = quit", (10, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 160, 160), 1)


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam.")
        return

    # Disable PyAutoGUI fail-safe pause for smoother scrolling
    pyautogui.PAUSE = 0

    last_scroll_time = 0.0
    prev_time        = time.time()

    print("=" * 50)
    print("  Pure OpenCV Gesture Scroll  |  No MediaPipe")
    print("=" * 50)
    print("  Open Palm  →  Scroll UP")
    print("  Closed Fist →  Scroll DOWN")
    print("  Press  Q   →  Quit")
    print("=" * 50)

    rx1, ry1 = ROI_TOP_LEFT
    rx2, ry2 = ROI_BOT_RIGHT

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)          # Mirror for natural selfie view
        roi   = frame[ry1:ry2, rx1:rx2].copy()

        # ── Step 1: Skin segmentation ──────────────────────────────────────
        mask = get_skin_mask(roi)

        # ── Step 2: Find contours ──────────────────────────────────────────
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_SIMPLE)

        gesture      = "none"
        count_defects = 0

        if contours:
            # Largest contour = hand
            contour = max(contours, key=cv2.contourArea)

            if cv2.contourArea(contour) > MIN_CONTOUR_AREA:
                # ── Step 3: Convex hull & defects ─────────────────────────
                hull         = cv2.convexHull(contour)
                hull_indices = cv2.convexHull(contour, returnPoints=False)

                try:
                    defects = cv2.convexityDefects(contour, hull_indices)
                except cv2.error:
                    defects = None

                count_defects, valleys = count_fingers(defects, contour)

                # ── Step 4: Draw visual feedback ──────────────────────────
                cv2.drawContours(roi, [contour], -1, (0, 255, 0),   2)
                cv2.drawContours(roi, [hull],    -1, (0, 100, 255), 2)
                for pt in valleys:
                    cv2.circle(roi, pt, 7, (255, 50, 50), -1)

                # ── Step 5: Classify gesture ──────────────────────────────
                if count_defects >= 4:
                    gesture = "scroll_up"
                elif count_defects == 0:
                    gesture = "scroll_down"

        # Paste ROI back (with drawings) into the main frame
        frame[ry1:ry2, rx1:rx2] = roi

        # ── Step 6: Execute scroll with cooldown ───────────────────────────
        current_time = time.time()
        if (current_time - last_scroll_time) > SCROLL_DELAY:
            if gesture == "scroll_up":
                pyautogui.scroll(SCROLL_SPEED)
                last_scroll_time = current_time
            elif gesture == "scroll_down":
                pyautogui.scroll(-SCROLL_SPEED)
                last_scroll_time = current_time

        # ── Step 7: FPS + UI overlay ───────────────────────────────────────
        fps       = 1.0 / max(current_time - prev_time, 1e-6)
        prev_time = current_time
        draw_ui(frame, gesture, count_defects, fps)

        # Optional: show the binary mask for debugging
        mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        cv2.imshow('Skin Mask (debug)', mask_bgr)

        cv2.imshow('Gesture Scroll  |  Pure OpenCV', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Session ended.")


if __name__ == "__main__":
    main()