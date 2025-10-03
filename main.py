import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import math
import time
import threading
from collections import deque
from enum import Enum
import json


class GestureMode(Enum):
    MOUSE_CONTROL = "mouse"
    MEDIA_CONTROL = "media"
    SYSTEM_CONTROL = "system"
    WEB_CONTROL = "web"


class AdvancedGestureController:
    def __init__(self):
        # MediaPipe initialization
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.8,
            min_tracking_confidence=0.7
        )
        self.mp_draw = mp.solutions.drawing_utils
        self.mp_face = mp.solutions.face_detection
        self.face_detection = self.mp_face.FaceDetection(min_detection_confidence=0.5)

        # Screen and camera setup
        self.screen_width, self.screen_height = pyautogui.size()
        self.camera_width, self.camera_height = 1280, 720

        # Gesture tracking
        self.gesture_history = deque(maxlen=15)
        self.gesture_confidence = {}
        self.last_gesture = "none"
        self.gesture_start_time = time.time()
        self.gesture_hold_duration = 0

        # Movement and control
        self.cursor_smoothing = 0.3
        self.prev_cursor = [0, 0]
        self.click_threshold = 25
        self.pinch_threshold = 40
        self.swipe_threshold = 100

        # Multi-mode control
        self.current_mode = GestureMode.MOUSE_CONTROL
        self.mode_switch_cooldown = 2.0
        self.last_mode_switch = time.time()

        # Advanced features
        self.air_drawing = False
        self.drawing_points = []
        self.zoom_level = 1.0
        self.volume_control_active = False
        self.brightness_control_active = False

        # Performance tracking
        self.fps_counter = 0
        self.fps_start_time = time.time()
        self.current_fps = 0

        # Voice feedback simulation
        self.voice_enabled = True

        # Gesture calibration
        self.calibration_data = {
            'click_sensitivity': 0.7,
            'movement_sensitivity': 1.0,
            'gesture_threshold': 0.8
        }

        # Disable pyautogui safety
        pyautogui.FAILSAFE = False
        pyautogui.PAUSE = 0.01

        print("🤖 Advanced AI Gesture Controller Initialized!")
        print("=" * 60)
        self.print_controls()

    def print_controls(self):
        """Display available controls"""
        controls = {
            "MOUSE MODE": [
                "✋ Open Hand → Mouse Movement",
                "👆 Point → Left Click",
                "✌️ Peace → Right Click",
                "🤏 Pinch → Drag & Drop",
                "👍 Thumbs Up → Scroll Up",
                "👎 Thumbs Down → Scroll Down"
            ],
            "MEDIA MODE": [
                "✊ Fist → Play/Pause",
                "🤘 Rock → Next Track",
                "🤟 Love → Previous Track",
                "🤏 Pinch → Volume Control",
                "👋 Wave → Mute/Unmute"
            ],
            "SYSTEM MODE": [
                "✋ Open → Desktop",
                "✊ Fist → Minimize All",
                "👆 Point → Alt+Tab",
                "🤏 Pinch → Zoom In/Out",
                "🖖 Spock → Screenshot"
            ],
            "SPECIAL": [
                "🙌 Both Hands Up → Switch Mode",
                "✊✋ Fist+Open → Calibrate",
                "👏 Clap → Voice Toggle"
            ]
        }

        for mode, gestures in controls.items():
            print(f"\n{mode}:")
            for gesture in gestures:
                print(f"  {gesture}")

        print(f"\nCurrent Mode: {self.current_mode.value.upper()}")
        print("Press 'q' to quit, 'c' to calibrate, 'm' to switch mode")

    def calculate_distance(self, p1, p2):
        """Calculate distance between two points"""
        return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)

    def calculate_angle(self, p1, p2, p3):
        """Calculate angle between three points"""
        v1 = np.array([p1[0] - p2[0], p1[1] - p2[1]])
        v2 = np.array([p3[0] - p2[0], p3[1] - p2[1]])

        cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
        return np.arccos(np.clip(cos_angle, -1.0, 1.0)) * 180 / np.pi

    def detect_advanced_gesture(self, landmarks):
        """Advanced gesture recognition with confidence scoring"""
        if not landmarks:
            return "none", 0.0

        # Key points
        thumb_tip, thumb_ip, thumb_mcp = landmarks[4], landmarks[3], landmarks[2]
        index_tip, index_pip, index_mcp = landmarks[8], landmarks[6], landmarks[5]
        middle_tip, middle_pip, middle_mcp = landmarks[12], landmarks[10], landmarks[9]
        ring_tip, ring_pip, ring_mcp = landmarks[16], landmarks[14], landmarks[13]
        pinky_tip, pinky_pip, pinky_mcp = landmarks[20], landmarks[18], landmarks[17]
        wrist = landmarks[0]

        # Finger extension detection
        fingers_up = []

        # Thumb (special case for different orientations)
        if thumb_tip[0] > thumb_ip[0]:  # Right hand
            fingers_up.append(1 if thumb_tip[0] > thumb_mcp[0] else 0)
        else:  # Left hand
            fingers_up.append(1 if thumb_tip[0] < thumb_mcp[0] else 0)

        # Other fingers
        for tip, pip in [(index_tip, index_pip), (middle_tip, middle_pip),
                         (ring_tip, ring_pip), (pinky_tip, pinky_pip)]:
            fingers_up.append(1 if tip[1] < pip[1] else 0)

        # Distance calculations
        thumb_index_dist = self.calculate_distance(thumb_tip, index_tip)
        index_middle_dist = self.calculate_distance(index_tip, middle_tip)

        # Gesture recognition with confidence
        gesture, confidence = self.classify_gesture(
            fingers_up, thumb_index_dist, index_middle_dist, landmarks
        )

        return gesture, confidence

    def classify_gesture(self, fingers, thumb_index_dist, index_middle_dist, landmarks):
        """Classify gesture based on finger positions and distances"""
        gesture_scores = {}

        # Open hand (all fingers up)
        if fingers == [1, 1, 1, 1, 1]:
            gesture_scores["open_hand"] = 0.95

        # Point (only index up)
        elif fingers == [0, 1, 0, 0, 0]:
            gesture_scores["point"] = 0.9

        # Peace sign
        elif fingers == [0, 1, 1, 0, 0]:
            gesture_scores["peace"] = 0.9

        # Thumbs up
        elif fingers == [1, 0, 0, 0, 0]:
            gesture_scores["thumbs_up"] = 0.85

        # Fist (no fingers up)
        elif fingers == [0, 0, 0, 0, 0]:
            gesture_scores["fist"] = 0.9

        # Rock sign
        elif fingers == [0, 1, 0, 0, 1]:
            gesture_scores["rock"] = 0.8

        # Love sign
        elif fingers == [1, 1, 0, 0, 1]:
            gesture_scores["love"] = 0.8

        # Spock sign
        elif fingers == [1, 1, 1, 0, 0] or fingers == [0, 0, 1, 1, 1]:
            gesture_scores["spock"] = 0.75

        # Pinch gesture (distance-based)
        if thumb_index_dist < self.pinch_threshold:
            gesture_scores["pinch"] = 0.85

        # OK sign
        if thumb_index_dist < 30 and fingers[2] == 1 and fingers[3] == 1 and fingers[4] == 1:
            gesture_scores["ok"] = 0.8

        # Return highest confidence gesture
        if gesture_scores:
            best_gesture = max(gesture_scores.items(), key=lambda x: x[1])
            return best_gesture[0], best_gesture[1]

        return "none", 0.0

    def detect_two_hand_gestures(self, results):
        """Detect gestures requiring both hands"""
        if not results.multi_hand_landmarks or len(results.multi_hand_landmarks) < 2:
            return "none", 0.0

        hand1_landmarks = self.extract_landmarks(results.multi_hand_landmarks[0])
        hand2_landmarks = self.extract_landmarks(results.multi_hand_landmarks[1])

        # Both hands up (mode switch)
        hand1_y = np.mean([lm[1] for lm in hand1_landmarks])
        hand2_y = np.mean([lm[1] for lm in hand2_landmarks])

        if hand1_y < 200 and hand2_y < 200:  # Both hands in upper part of frame
            return "both_hands_up", 0.9

        # Clap detection (hands close together)
        hand1_center = np.mean(hand1_landmarks, axis=0)
        hand2_center = np.mean(hand2_landmarks, axis=0)
        distance = self.calculate_distance(hand1_center, hand2_center)

        if distance < 100:
            return "clap", 0.8

        return "none", 0.0

    def extract_landmarks(self, hand_landmarks):
        """Extract landmark coordinates"""
        return [[lm.x * self.camera_width, lm.y * self.camera_height]
                for lm in hand_landmarks.landmark]

    def smooth_cursor_movement(self, target_x, target_y):
        """Apply smoothing to cursor movement"""
        smooth_x = self.prev_cursor[0] + (target_x - self.prev_cursor[0]) * self.cursor_smoothing
        smooth_y = self.prev_cursor[1] + (target_y - self.prev_cursor[1]) * self.cursor_smoothing

        self.prev_cursor = [smooth_x, smooth_y]
        return int(smooth_x), int(smooth_y)

    def execute_mouse_mode(self, gesture, landmarks, confidence):
        """Execute mouse control gestures"""
        if gesture == "open_hand" and confidence > 0.7:
            # Mouse movement using index finger
            index_tip = landmarks[8]
            screen_x = np.interp(index_tip[0], [100, self.camera_width - 100], [0, self.screen_width])
            screen_y = np.interp(index_tip[1], [100, self.camera_height - 100], [0, self.screen_height])

            smooth_x, smooth_y = self.smooth_cursor_movement(screen_x, screen_y)
            pyautogui.moveTo(smooth_x, smooth_y)

        elif gesture == "point" and confidence > 0.8:
            pyautogui.click()
            self.voice_feedback("Left click")
            time.sleep(0.3)

        elif gesture == "peace" and confidence > 0.8:
            pyautogui.rightClick()
            self.voice_feedback("Right click")
            time.sleep(0.3)

        elif gesture == "pinch" and confidence > 0.7:
            pyautogui.drag(0, 0, duration=0.1)  # Start drag

        elif gesture == "thumbs_up":
            pyautogui.scroll(3)

        elif gesture == "thumbs_down":
            pyautogui.scroll(-3)

    def execute_media_mode(self, gesture, landmarks, confidence):
        """Execute media control gestures"""
        if gesture == "fist" and confidence > 0.8:
            pyautogui.press('playpause')
            self.voice_feedback("Play pause")
            time.sleep(0.5)

        elif gesture == "rock" and confidence > 0.7:
            pyautogui.press('nexttrack')
            self.voice_feedback("Next track")
            time.sleep(0.5)

        elif gesture == "love" and confidence > 0.7:
            pyautogui.press('prevtrack')
            self.voice_feedback("Previous track")
            time.sleep(0.5)

        elif gesture == "pinch" and confidence > 0.7:
            # Volume control based on pinch distance
            thumb_pos = landmarks[4]
            index_pos = landmarks[8]
            distance = self.calculate_distance(thumb_pos, index_pos)

            if distance < 20:
                pyautogui.press('volumedown')
            elif distance > 80:
                pyautogui.press('volumeup')

    def execute_system_mode(self, gesture, landmarks, confidence):
        """Execute system control gestures"""
        if gesture == "open_hand" and confidence > 0.8:
            pyautogui.hotkey('win', 'd')  # Show desktop
            self.voice_feedback("Desktop")
            time.sleep(0.5)

        elif gesture == "fist" and confidence > 0.8:
            pyautogui.hotkey('win', 'm')  # Minimize all
            self.voice_feedback("Minimize all")
            time.sleep(0.5)

        elif gesture == "point" and confidence > 0.8:
            pyautogui.hotkey('alt', 'tab')  # Alt+Tab
            self.voice_feedback("Switch window")
            time.sleep(0.5)

        elif gesture == "spock" and confidence > 0.7:
            pyautogui.hotkey('win', 'shift', 's')  # Screenshot
            self.voice_feedback("Screenshot")
            time.sleep(0.5)

    def voice_feedback(self, message):
        """Simulate voice feedback"""
        if self.voice_enabled:
            print(f"🔊 {message}")

    def switch_mode(self):
        """Switch between control modes"""
        modes = list(GestureMode)
        current_index = modes.index(self.current_mode)
        self.current_mode = modes[(current_index + 1) % len(modes)]

        self.voice_feedback(f"Switched to {self.current_mode.value} mode")
        print(f"\n🔄 Mode: {self.current_mode.value.upper()}")

    def draw_ui_overlay(self, frame, gesture, confidence, fps):
        """Draw UI overlay with information"""
        height, width = frame.shape[:2]

        # Semi-transparent overlay
        overlay = frame.copy()

        # Mode indicator
        mode_color = {
            GestureMode.MOUSE_CONTROL: (0, 255, 0),
            GestureMode.MEDIA_CONTROL: (255, 0, 0),
            GestureMode.SYSTEM_CONTROL: (0, 0, 255),
            GestureMode.WEB_CONTROL: (255, 255, 0)
        }

        cv2.rectangle(overlay, (10, 10), (300, 80), mode_color[self.current_mode], -1)
        cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)

        # Text information
        cv2.putText(frame, f"Mode: {self.current_mode.value.upper()}",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"Gesture: {gesture} ({confidence:.2f})",
                    (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # FPS counter
        cv2.putText(frame, f"FPS: {fps}",
                    (width - 100, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # Instructions
        instructions = [
            "Controls:",
            "Q - Quit",
            "M - Switch Mode",
            "C - Calibrate",
            "V - Voice Toggle"
        ]

        for i, text in enumerate(instructions):
            cv2.putText(frame, text, (20, height - 120 + i * 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

    def calibrate_gestures(self):
        """Calibrate gesture recognition parameters"""
        print("🎯 Calibration mode - Show different gestures to improve accuracy")
        # Calibration logic would go here
        self.voice_feedback("Calibration complete")

    def run(self):
        """Main execution loop"""
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.camera_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.camera_height)
        cap.set(cv2.CAP_PROP_FPS, 30)

        print("\n🚀 Starting Advanced Gesture Control System...")
        print("Show your hands to start controlling!")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Flip frame for mirror effect
            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Process hands
            hand_results = self.hands.process(rgb_frame)

            # Initialize gesture variables
            gesture, confidence = "none", 0.0

            # Check for two-hand gestures first
            two_hand_gesture, two_hand_conf = self.detect_two_hand_gestures(hand_results)

            if two_hand_gesture == "both_hands_up" and two_hand_conf > 0.8:
                current_time = time.time()
                if current_time - self.last_mode_switch > self.mode_switch_cooldown:
                    self.switch_mode()
                    self.last_mode_switch = current_time

            elif two_hand_gesture == "clap":
                self.voice_enabled = not self.voice_enabled
                self.voice_feedback("Voice toggled")
                time.sleep(0.5)

            # Single hand gesture detection
            elif hand_results.multi_hand_landmarks:
                for hand_landmarks in hand_results.multi_hand_landmarks:
                    landmarks = self.extract_landmarks(hand_landmarks)
                    gesture, confidence = self.detect_advanced_gesture(landmarks)

                    # Execute gestures based on current mode
                    if confidence > 0.6:
                        if self.current_mode == GestureMode.MOUSE_CONTROL:
                            self.execute_mouse_mode(gesture, landmarks, confidence)
                        elif self.current_mode == GestureMode.MEDIA_CONTROL:
                            self.execute_media_mode(gesture, landmarks, confidence)
                        elif self.current_mode == GestureMode.SYSTEM_CONTROL:
                            self.execute_system_mode(gesture, landmarks, confidence)

                    # Draw landmarks
                    self.mp_draw.draw_landmarks(
                        frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)

            # Calculate FPS
            self.fps_counter += 1
            if time.time() - self.fps_start_time > 1.0:
                self.current_fps = self.fps_counter
                self.fps_counter = 0
                self.fps_start_time = time.time()

            # Draw UI overlay
            self.draw_ui_overlay(frame, gesture, confidence, self.current_fps)

            # Display frame
            cv2.imshow('Advanced AI Gesture Controller', frame)

            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('m'):
                self.switch_mode()
            elif key == ord('c'):
                self.calibrate_gestures()
            elif key == ord('v'):
                self.voice_enabled = not self.voice_enabled
                self.voice_feedback("Voice toggled")

        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        print("👋 Advanced Gesture Controller Stopped!")


def main():
    """Main function with error handling"""
    try:
        print("🤖 Initializing Advanced AI Gesture Controller...")
        controller = AdvancedGestureController()
        controller.run()
    except KeyboardInterrupt:
        print("\n⛔ Interrupted by user")
    except ImportError as e:
        print(f"❌ Missing dependency: {e}")
        print("Install with: pip install opencv-python mediapipe pyautogui numpy")
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        print("Check your camera connection and permissions")


if __name__ == "__main__":
    main()