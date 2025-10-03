import cv2
import time
import pyautogui
from collections import deque
from hand_detection_module import hand_detector

class GestureController:
    def __init__(self):
        self.detector = hand_detector()
        
        # Swipe detection parameters
        self.prev_positions = deque(maxlen=7)
        self.swipe_threshold = 80
        self.time_threshold = 1.2
        self.cooldown_time = 1.5
        
        # Position filtering
        self.last_stable_pos = None
        self.position_tolerance = 200
        
        # Fist detection parameters
        self.fist_hold_time = 2.0
        self.fist_start_time = None
        self.is_fist_detected = False
        
        # Finger landmark indices
        self.FINGER_TIPS = [4, 8, 12, 16, 20]
        self.FINGER_PIPS = [3, 6, 10, 14, 18]
        
        # Gesture timing
        self.last_gesture_time = 0
        
        pyautogui.FAILSAFE = False
        
    def detect_swipe(self, landmarks):
        """Detect left/right swipe gestures using index finger tip"""
        if len(landmarks) < 9:
            return None
            
        index_tip = landmarks[8]
        current_pos = (index_tip[1], index_tip[2])
        current_time = time.time()
        
        # Filter out erratic position jumps
        if self.last_stable_pos is not None:
            distance = ((current_pos[0] - self.last_stable_pos[0])**2 + 
                       (current_pos[1] - self.last_stable_pos[1])**2)**0.5
            if distance > self.position_tolerance:
                return None
        
        self.last_stable_pos = current_pos
        self.prev_positions.append((current_pos, current_time))
        
        if len(self.prev_positions) < 3:
            return None
            
        if current_time - self.last_gesture_time < self.cooldown_time:
            return None
            
        start_pos, start_time = self.prev_positions[0]
        end_pos, end_time = self.prev_positions[-1]
        
        if end_time - start_time > self.time_threshold:
            return None
            
        # Calculate movement
        horizontal_movement = end_pos[0] - start_pos[0]
        vertical_movement = abs(end_pos[1] - start_pos[1])
        
        # Check if horizontal movement is significant and vertical is minimal
        if abs(horizontal_movement) > self.swipe_threshold and vertical_movement < 60:
            self.last_gesture_time = current_time
            self.prev_positions.clear()
            
            if horizontal_movement > 0:
                return "LEFT_SWIPE"
            else:
                return "RIGHT_SWIPE"

        return None
    
    def detect_fist(self, landmarks):
        """Detect closed fist gesture"""
        if len(landmarks) < 21:
            return False
        
        fingers_closed = 0
        
        # Check each finger (skip thumb)
        for i in range(1, 5):
            tip_idx = self.FINGER_TIPS[i]
            pip_idx = self.FINGER_PIPS[i]
            
            tip_y = landmarks[tip_idx][2]
            pip_y = landmarks[pip_idx][2]
            
            if tip_y > pip_y:
                fingers_closed += 1
        
        return fingers_closed >= 3
    
    def check_fist_hold(self, is_fist, current_time):
        """Check if fist has been held long enough"""
        if is_fist:
            if self.fist_start_time is None:
                self.fist_start_time = current_time
                self.is_fist_detected = True
            elif current_time - self.fist_start_time >= self.fist_hold_time:
                if current_time - self.last_gesture_time >= self.cooldown_time:
                    self.fist_start_time = None
                    self.last_gesture_time = current_time
                    return True
        else:
            self.fist_start_time = None
            self.is_fist_detected = False
        
        return False
    
    def execute_gesture(self, gesture):
        """Execute the corresponding action for detected gesture"""
        if gesture == "LEFT_SWIPE":
            print("← Previous Slide")
            time.sleep(0.1)
            pyautogui.press('left')
            time.sleep(0.1)
            
        elif gesture == "RIGHT_SWIPE":
            print("→ Next Slide")
            time.sleep(0.1)
            pyautogui.press('right')
            time.sleep(0.1)
            
        elif gesture == "FIST_MINIMIZE":
            print("Minimize (Win+D)")
            pyautogui.hotkey('win', 'd')
    
    def run(self):
        """Main loop for gesture control"""
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        print("=" * 60)
        print("Hand Gesture Controlled PowerPoint".center(60))
        print("=" * 60)
        print("\nControls:")
        print("  Swipe LEFT  → Previous Slide")
        print("  Swipe RIGHT → Next Slide")
        print("  Hold FIST   → Minimize (Win+D)")
        print("  • Press 'q' to quit")
        print("=" * 60 + "\n")
        
        while True:
            success, frame = cap.read()
            if not success:
                continue
                
            frame = cv2.flip(frame, 1)
            frame = self.detector.findHands(frame)
            landmarks = self.detector.findPosition(frame, draw=False)
            
            gesture = None
            fist_progress = 0
            
            if landmarks:
                # Check for fist gesture
                is_fist = self.detect_fist(landmarks)
                if self.check_fist_hold(is_fist, time.time()):
                    gesture = "FIST_MINIMIZE"
                
                # Calculate fist hold progress
                if self.fist_start_time is not None:
                    fist_progress = min(1.0, (time.time() - self.fist_start_time) / self.fist_hold_time)
                
                # Check for swipe if not making a fist
                if not is_fist and gesture is None:
                    gesture = self.detect_swipe(landmarks)
                    
                    if len(landmarks) > 8:
                        # Draw index finger tip
                        finger_pos = (landmarks[8][1], landmarks[8][2])
                        cv2.circle(frame, finger_pos, 10, (0, 255, 0), cv2.FILLED)
                
                # Draw fist hold progress bar
                if is_fist:
                    h, w, _ = frame.shape
                    bar_width = int(200 * fist_progress)
                    cv2.rectangle(frame, (w//2 - 100, 100), (w//2 - 100 + bar_width, 120), (0, 255, 255), -1)
                    cv2.rectangle(frame, (w//2 - 100, 100), (w//2 + 100, 120), (255, 255, 255), 2)
                    cv2.putText(frame, "Hold Fist...", (w//2 - 60, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    
            # Execute gesture if detected
            if gesture:
                self.execute_gesture(gesture)
                
            # Display status
            gesture_status = f"Status: {gesture if gesture else 'Ready'}"
            cv2.putText(frame, gesture_status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, "Press 'q' to quit", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            
            cv2.imshow("Gesture Control", frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
        cap.release()
        cv2.destroyAllWindows()
        print("\nGesture Control Stopped. Goodbye!")


if __name__ == "__main__":
    controller = GestureController()
    controller.run()
