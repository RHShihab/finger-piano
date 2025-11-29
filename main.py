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
import numpy as np
import pygame

# Initialize Hand Detector (max 1 hand for simplicity)
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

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

# Horizontal zone params (Y-position divides screen into zones for different pitches)
NUM_ZONES = 2           # Number of horizontal zones (octaves/semitones)
zone_boundaries = []    # Will be calculated based on image height
# Each finger plays at a different pitch offset (smaller steps for better harmony)
# Thumb plays base, other fingers play intervals (in semitones, not full octaves)
FINGER_PITCH_OFFSETS = {0: 0, 1: 3, 2: 5, 3: 7, 4: 10}  # thumb=0, index=minor 3rd, middle=perfect 4th, etc.
# Different base MIDI notes for each hand (left hand lower, right hand higher)
HAND_BASE_MIDI = {0: 48, 1: 60}  # hand 0 (left) = C3, hand 1 (right) = C4

# Smoothed landmark storage and per-finger position buffer
# smooth_landmarks is a dict mapping hand_index -> list of 21 smoothed (x,y) tuples
smooth_landmarks = {}
tip_y_buffer = {0: {i: deque(maxlen=TAP_BUF_LEN) for i in range(5)},
                1: {i: deque(maxlen=TAP_BUF_LEN) for i in range(5)}}

# Zone crossing detection per finger (to avoid repeated notes in same zone)
zone_state = {0: {i: -1 for i in range(5)}, 1: {i: -1 for i in range(5)}}

# Audio synth: simple additive piano-like tone generator
class AudioSynth:
    def __init__(self, sample_rate=44100):
        self.sr = sample_rate
        self.cache = {}
        # base MIDI note for leftmost key (C4)
        self.base_midi = 60

    def midi_to_freq(self, m):
        return 440.0 * 2 ** ((m - 69) / 12.0)

    def make_note_wave(self, midi_note, velocity=1.0, duration=1.2):
        key = (midi_note, int(velocity*100), int(duration*1000))
        if key in self.cache:
            return self.cache[key]
        freq = self.midi_to_freq(midi_note)
        t = np.linspace(0, duration, int(self.sr*duration), False)
        # additive harmonics for a piano-like tone
        wave = 0.6*np.sin(2*np.pi*freq*t)
        wave += 0.3*np.sin(2*np.pi*2*freq*t)*0.6
        wave += 0.15*np.sin(2*np.pi*3*freq*t)*0.4
        # exponential decay
        env = np.exp(-3.0 * t)
        audio = wave * env * velocity
        # normalize to int16
        audio *= 32767 / np.max(np.abs(audio))
        audio = audio.astype(np.int16)
        # Duplicate mono to stereo for pygame (C-contiguous)
        audio_stereo = np.array([audio, audio], dtype=np.int16).T
        audio_stereo = np.ascontiguousarray(audio_stereo)
        self.cache[key] = audio_stereo
        return audio_stereo

    def play_midi(self, midi_note, velocity=1.0, duration=1.2):
        audio = self.make_note_wave(midi_note, velocity, duration)
        # Convert to pygame sound and play
        sound = pygame.sndarray.make_sound(audio)
        sound.play()
        return sound

# Helper function to get zone index from Y position
def get_zone_from_y(y_pos, boundaries):
    """Return zone index (0..NUM_ZONES-1) based on Y position."""
    for i in range(len(boundaries) - 1):
        if boundaries[i] <= y_pos < boundaries[i + 1]:
            return i
    return NUM_ZONES - 1

# Helper function to get MIDI note from zone and finger
def get_note_from_zone_and_finger(zone_idx, finger_idx, hand_idx=0):
    """Map zone index, finger, and hand to MIDI note.
    Zone determines position within the range (0-7 semitones).
    Finger determines harmonic interval (via FINGER_PITCH_OFFSETS).
    Hand determines base octave (via HAND_BASE_MIDI).
    """
    pitch_offset = FINGER_PITCH_OFFSETS.get(finger_idx, 0)
    base_midi = HAND_BASE_MIDI.get(hand_idx, 60)
    return base_midi + zone_idx + pitch_offset

audio = AudioSynth()
NUM_KEYS = 12


def main():
    # Initialize pygame mixer for audio
    pygame.mixer.init(frequency=44100, size=-16, channels=1, buffer=512)
    
    # Initialize webcam and MediaPipe hands processor (created per-run to avoid import side-effects)
    cap = cv2.VideoCapture(0)
    hands_processor = mp_hands.Hands(static_image_mode=False,
                                     max_num_hands=2,
                                     min_detection_confidence=0.6,
                                     min_tracking_confidence=0.5)

    # Main loop
    while True:
        success, img = cap.read()
        if not success:
            break

        # Mirror the camera image horizontally (flip left-right)
        img = cv2.flip(img, 1)

        # Calculate zone boundaries on first frame
        global zone_boundaries
        if not zone_boundaries:
            height = img.shape[0]
            zone_boundaries = [int(height * i / NUM_ZONES) for i in range(NUM_ZONES + 1)]        # Create a copy for display
        display_img = img.copy()
        
        # Detect hands with MediaPipe (BGR -> RGB)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = hands_processor.process(img_rgb)

        if results.multi_hand_landmarks:
            h, w = img.shape[:2]
            # iterate over detected hands (up to 2)
            for hand_index, handlm in enumerate(results.multi_hand_landmarks):
                # Initialize buffers for this hand if not already present
                if hand_index not in tip_y_buffer:
                    tip_y_buffer[hand_index] = {i: deque(maxlen=TAP_BUF_LEN) for i in range(5)}
                    zone_state[hand_index] = {i: -1 for i in range(5)}
                    tap_cooldown[hand_index] = {i: 0 for i in range(5)}
                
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
                        # map tip x to key index and play note
                        img_w = display_img.shape[1]
                        key_width = img_w / NUM_KEYS
                        key_idx = int(min(NUM_KEYS-1, max(0, tip[0] // key_width)))
                        midi_note = audio.base_midi + key_idx
                        # map vy to velocity (0.15..1.0)
                        vel = min(1.0, max(0.15, abs(vy) / 1500.0))
                        try:
                            sound = audio.play_midi(midi_note, velocity=vel, duration=0.9)
                        except Exception as e:
                            print(f"Audio playback error: {e}")

                    # Zone-based tone detection: play note ONLY when finger crosses from one zone to another (downward only)
                    current_zone = get_zone_from_y(tip[1], zone_boundaries)
                    prev_zone = zone_state[hand_index][f]
                    
                    # Update zone state
                    zone_state[hand_index][f] = current_zone
                    
                    # Play tone only if:
                    # 1. Finger moved to a different zone
                    # 2. Previous zone was valid (not -1, initial state)
                    # 3. Current zone > prev_zone (moving downward, increasing zone index)
                    if current_zone != prev_zone and prev_zone != -1 and current_zone > prev_zone:
                        # Get note from new zone, finger, and hand - play it
                        zone_midi_note = get_note_from_zone_and_finger(current_zone, f, hand_index)
                        # Map velocity based on downward speed
                        vel_zone = min(1.0, max(0.15, abs(vy) / 1500.0))
                        try:
                            sound = audio.play_midi(zone_midi_note, velocity=vel_zone, duration=0.6)
                            cv2.putText(display_img, f"F{f} Zone{current_zone}", (tip[0]-20, tip[1]-50), 
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 1)
                        except Exception as e:
                            pass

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

        # Draw horizontal zone lines on display
        width = display_img.shape[1]
        for i, y_boundary in enumerate(zone_boundaries[1:-1], 1):  # Skip first and last boundaries
            cv2.line(display_img, (0, y_boundary), (width, y_boundary), (100, 100, 100), 1)
            # Add zone label
            cv2.putText(display_img, f"Zone{i-1}", (width-80, y_boundary+15), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 100, 100), 1)

        # Display the frame
        cv2.imshow("Finger Detection", display_img)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Cleanup
    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()