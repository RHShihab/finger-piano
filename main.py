# ==========================
# YOLO Finger Detection
# ==========================

from ultralytics import YOLO
import cv2
import cvzone
import mediapipe as mp
import math
import time
from collections import deque

# Initialize webcam
cap = cv2.VideoCapture(0)

# Initialize Hand Detector (max 1 hand for simplicity)
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands_processor = mp_hands.Hands(static_image_mode=False,
                                  max_num_hands=2,
                                  min_detection_confidence=0.6,
                                  min_tracking_confidence=0.5)

# State for motion tracking (store previous landmark positions and times)
# Per-hand state: use dict keyed by hand index (0 or 1)
prev_landmarks = {}
prev_time = {}

# Smoothed landmarks per hand
smooth_landmarks = {}

# Utility: angle between three points (in degrees)
def angle_between(a, b, c):
    # a, b, c are (x, y)
    BA = (a[0]-b[0], a[1]-b[1])
    BC = (c[0]-b[0], c[1]-b[1])
    dot = BA[0]*BC[0] + BA[1]*BC[1]
    magBA = math.hypot(BA[0], BA[1])
    magBC = math.hypot(BC[0], BC[1])
    if magBA * magBC == 0:
        return 0.0
    cosang = max(-1.0, min(1.0, dot / (magBA * magBC)))
    return math.degrees(math.acos(cosang))

# Simple tap detector params
TAP_VEL_THRESHOLD = 700.0  # pixels per second approximate
TAP_DESCEND_THRESHOLD = 15  # pixels
tap_cooldown = {0: {i: 0 for i in range(5)}, 1: {i: 0 for i in range(5)}}

# Smoothing and tap buffer params
ALPHA_LANDMARK = 0.6    # EMA for landmark smoothing
ALPHA_VEL = 0.4         # EMA for velocity smoothing (not currently applied to vector components)
TAP_PX_DESCEND = 20     # pixels of downward motion required within buffer
TAP_BUF_LEN = 6         # number of frames to keep for descent check
COOLDOWN_MS = 300       # per-finger cooldown after tap

# Smoothed landmark storage and per-finger position buffer
# smooth_landmarks is a dict mapping hand_index -> list of 21 smoothed (x,y) tuples
smooth_landmarks = {}
tip_y_buffer = {0: {i: deque(maxlen=TAP_BUF_LEN) for i in range(5)},
                1: {i: deque(maxlen=TAP_BUF_LEN) for i in range(5)}}



# Main loop
while True:
    success, img = cap.read()
    if not success:
        break

    # Create a copy for display
    display_img = img.copy()
    
    # Detect hands with MediaPipe (BGR -> RGB)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands_processor.process(img_rgb)

    if results.multi_hand_landmarks:
        h, w = img.shape[:2]
        # iterate over detected hands (up to 2)
        for hand_index, handlm in enumerate(results.multi_hand_landmarks):
            # convert MediaPipe normalized landmarks to pixel coords
            lmList = []
            for idx, lm in enumerate(handlm.landmark):
                x_px = int(lm.x * w)
                y_px = int(lm.y * h)
                lmList.append([idx, x_px, y_px])
            # convert to simple [(x,y)] indexed by landmark id (0..20)
            pts = [None]*21
            for i, lm in enumerate(lmList):
                try:
                    if len(lm) >= 3 and isinstance(lm[0], (int,)):
                        idx = int(lm[0])
                        x = int(lm[1]); y = int(lm[2])
                    elif len(lm) >= 2:
                        idx = i
                        x = int(lm[0]); y = int(lm[1])
                    else:
                        continue
                    if 0 <= idx < 21:
                        pts[idx] = (x, y)
                except Exception:
                    continue

            # compute joint angles for each finger: using 3 points for each joint
        # finger landmark mapping (MCP - PIP - DIP - TIP):
        finger_idx = {
            0: [1, 2, 3, 4],    # thumb
            1: [5, 6, 7, 8],    # index
            2: [9, 10, 11, 12], # middle
            3: [13, 14, 15, 16],# ring
            4: [17, 18, 19, 20] # pinky
        }

        angles = {i: {} for i in range(5)}
        for f, ids in finger_idx.items():
            # compute angle at PIP (using MCP, PIP, DIP)
            if pts[ids[0]] and pts[ids[1]] and pts[ids[2]]:
                ang_pip = angle_between(pts[ids[0]], pts[ids[1]], pts[ids[2]])
                angles[f]['pip'] = ang_pip
            else:
                angles[f]['pip'] = None
            # compute angle at MCP (using wrist, MCP, PIP) where wrist id = 0
            if pts[0] and pts[ids[0]] and pts[ids[1]]:
                ang_mcp = angle_between(pts[0], pts[ids[0]], pts[ids[1]])
                angles[f]['mcp'] = ang_mcp
            else:
                angles[f]['mcp'] = None

            # simple finger count heuristic: consider finger extended if TIP above PIP in y
            totalFingers = 0
            for f, ids in finger_idx.items():
                tip = pts[ids[3]]
                pip = pts[ids[1]]
                if tip and pip and tip[1] < pip[1]:
                    totalFingers += 1

            # compute fingertip velocities and apply EMA smoothing to landmarks
            curr_time = time.time()
            velocities = {i: (0.0, 0.0) for i in range(5)}
            # initialize smooth_landmarks for this hand on first valid frame
            if hand_index not in smooth_landmarks or smooth_landmarks[hand_index] is None:
                smooth_landmarks[hand_index] = [None]*21
                for i in range(21):
                    smooth_landmarks[hand_index][i] = pts[i]

            # EMA smooth landmarks (per-hand)
            for i in range(21):
                if pts[i] is None:
                    continue
                if smooth_landmarks[hand_index][i] is None:
                    smooth_landmarks[hand_index][i] = pts[i]
                else:
                    sx, sy = smooth_landmarks[hand_index][i]
                    nx, ny = pts[i]
                    smooth_landmarks[hand_index][i] = (int(ALPHA_LANDMARK*nx + (1-ALPHA_LANDMARK)*sx),
                                                        int(ALPHA_LANDMARK*ny + (1-ALPHA_LANDMARK)*sy))

            # compute velocities using prev per-hand landmarks/time
            if hand_index in prev_landmarks and hand_index in prev_time and prev_landmarks[hand_index] and prev_time[hand_index]:
                dt = curr_time - prev_time[hand_index]
                if dt <= 0:
                    dt = 1e-6
                # dynamic velocity threshold scaled by image diagonal and frame dt
                img_diag = math.hypot(display_img.shape[0], display_img.shape[1])
                V_down = TAP_VEL_THRESHOLD * (img_diag / 1000.0)
                for f, ids in finger_idx.items():
                    tip_id = ids[3]
                    cur = smooth_landmarks[hand_index][tip_id]
                    prev = prev_landmarks[hand_index][tip_id]
                    if cur and prev:
                        dx = cur[0] - prev[0]
                        dy = cur[1] - prev[1]
                        vx = dx/dt; vy = dy/dt
                        # apply light EMA on velocities (component-wise)
                        pvx, pvy = velocities.get(f, (0.0, 0.0))
                        svx = int(ALPHA_VEL*vx + (1-ALPHA_VEL)*pvx)
                        svy = int(ALPHA_VEL*vy + (1-ALPHA_VEL)*pvy)
                        velocities[f] = (svx, svy)
                    else:
                        velocities[f] = (0.0, 0.0)
            else:
                # no prev frame for this hand: velocities remain zeros
                pass

        # annotate angles and velocities on display_img
        for f, ids in finger_idx.items():
            tip = smooth_landmarks[hand_index][ids[3]] if hand_index in smooth_landmarks else None
            pip_ang = angles[f].get('pip')
            mcp_ang = angles[f].get('mcp')
            vx, vy = velocities.get(f, (0.0,0.0))
            if tip:
                cv2.circle(display_img, tip, 6, (0,255,255), cv2.FILLED)
                y = tip[1]
                x = tip[0]
                txt = f"F{f} v:{int(math.hypot(vx,vy))} angP:{int(pip_ang) if pip_ang else '-'}"
                cv2.putText(display_img, txt, (x+10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

        # detect tap/press events: a fast downward velocity (positive y) and near surface
        height, width = img.shape[:2]
        for f, (vx, vy) in velocities.items():
            tip_id = finger_idx[f][3]
            tip = smooth_landmarks[hand_index][tip_id] if hand_index in smooth_landmarks else None
            if not tip:
                continue
            speed = math.hypot(vx, vy)
            # detect quick downward motion exceeding threshold and not in cooldown
            now_ms = int(curr_time*1000)
            # update tip Y buffer for this hand
            tip_y_buffer[hand_index][f].append(tip[1])
            tapped = False
            if len(tip_y_buffer[hand_index][f]) >= 2:
                # check descent over buffer
                descent = tip_y_buffer[hand_index][f][0] - tip_y_buffer[hand_index][f][-1]
                # dynamic V_down threshold scaled by image diag
                img_diag = math.hypot(display_img.shape[0], display_img.shape[1])
                V_down = TAP_VEL_THRESHOLD * (img_diag / 1000.0)
                if vy > V_down and descent >= TAP_PX_DESCEND and (now_ms - tap_cooldown[hand_index][f] > COOLDOWN_MS):
                    tapped = True
            if tapped:
                cv2.putText(display_img, f"Hand{hand_index} Tap F{f}", (tip[0], tip[1]-30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,255), 2)
                tap_cooldown[hand_index][f] = now_ms

        # store current landmarks for next frame (per-hand)
        prev_landmarks[hand_index] = [None]*21
        for i in range(21):
            prev_landmarks[hand_index][i] = pts[i]
        prev_time[hand_index] = curr_time

        # Display number of fingers for this hand
        # position the text per hand so both are readable
        text_x = 50 if hand_index == 0 else 350
        cv2.putText(display_img, f'Hand{hand_index} Fingers: {totalFingers}', (text_x, 80 + 30*hand_index),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

        # If 1 finger detected
        if totalFingers == 1:
            cv2.putText(display_img, f"Hand{hand_index} - 1 Finger", (text_x, 120 + 30*hand_index),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        elif totalFingers == 2:
            cv2.putText(display_img, f"Hand{hand_index} - 2 Fingers", (text_x, 120 + 30*hand_index),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    # Display the frame
    cv2.imshow("Finger Detection", display_img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()