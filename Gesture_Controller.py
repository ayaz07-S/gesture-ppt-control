import cv2
import time
import pyautogui
from collections import deque
from hand_detection_module import hand_detector

class GestureController:
    def __init__(self):
        self.detector = hand_detector()
        
        # Swipe detection parameters
        self.prev_positions = deque(maxlen=5)   # Store last 5 positions (shorter)
        self.swipe_threshold = 60   # Minimum distance for swipe (reduced further)
        self.time_threshold = 1.0   # Maximum time for swipe (increased)
        self.cooldown_time = 1.5    # Cooldown between gestures
        
        # Add position filtering to handle erratic detections
        self.last_stable_pos = None
        self.position_tolerance = 200  # Max jump allowed between frames
        self.last_gesture_time = 0
        
        # Gesture state tracking
        self.gesture_start_time = None
        self.gesture_start_pos = None
        
        # Disable pyautogui failsafe for smoother operation
        pyautogui.FAILSAFE = False
        
    def detect_swipe(self, landmarks):
        """Detect left/right swipe gestures using index finger tip (landmark 8)"""
        if len(landmarks) < 9:  # Need at least 9 landmarks including index finger tip
            return None
            
        # Get index finger tip position (landmark 8)
        index_tip = landmarks[8]
        current_pos = (index_tip[1], index_tip[2])  # (x, y) coordinates
        current_time = time.time()
        
        # Filter out erratic position jumps
        if self.last_stable_pos is not None:
            distance = ((current_pos[0] - self.last_stable_pos[0])**2 + 
                       (current_pos[1] - self.last_stable_pos[1])**2)**0.5
            if distance > self.position_tolerance:
                return None
        
        self.last_stable_pos = current_pos
        
        # Add current position with timestamp
        self.prev_positions.append((current_pos, current_time))
        
        # Need at least 3 positions to detect movement
        if len(self.prev_positions) < 3:
            return None
            
        # Check if enough time has passed since last gesture
        if current_time - self.last_gesture_time < self.cooldown_time:
            return None
            
        # Get start and end positions within time threshold
        start_pos, start_time = self.prev_positions[0]
        end_pos, end_time = self.prev_positions[-1]
        
        # Check if gesture is within time threshold
        if end_time - start_time > self.time_threshold:
            return None
            
        # Calculate horizontal movement
        horizontal_movement = end_pos[0] - start_pos[0]
        vertical_movement = abs(end_pos[1] - start_pos[1])
        
        # Check if horizontal movement is significant and vertical is minimal
        if abs(horizontal_movement) > self.swipe_threshold and vertical_movement < 100:
            self.last_gesture_time = current_time
            
            if horizontal_movement > 0:
                return "RIGHT_SWIPE"
            else:
                return "LEFT_SWIPE"
                
        return None
    
    def execute_gesture(self, gesture):
        """Execute the corresponding action for the detected gesture"""
        if gesture == "LEFT_SWIPE":
            print("← Left Swipe Detected - Previous Slide")
            pyautogui.press('left')  # Send left arrow key
            
        elif gesture == "RIGHT_SWIPE":
            print("→ Right Swipe Detected - Next Slide")
            pyautogui.press('right')  # Send right arrow key
    
    def run(self):
        """Main loop for gesture control"""
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        print("Gesture Control Started!")
        print("Controls:")
        print("  - Swipe LEFT with index finger → Previous slide")
        print("  - Swipe RIGHT with index finger → Next slide")
        print("  - Press 'q' to quit")
        print("  - Ensure PowerPoint is in slideshow mode (F5)")
        print("Tips: Make slow, deliberate horizontal swipes for best accuracy")
        print("-" * 60)
        
        while True:
            success, frame = cap.read()
            if not success:
                continue
                
            # Flip frame horizontally for mirror effect
            frame = cv2.flip(frame, 1)
            
            # Detect hands
            frame = self.detector.findHands(frame)
            landmarks = self.detector.findPosition(frame, draw=False)
            
            # Detect gestures if hand is found
            gesture = None
            if landmarks:
                gesture = self.detect_swipe(landmarks)
                
                # Draw index finger tip for visual feedback
                if len(landmarks) > 8:
                    cv2.circle(frame, (landmarks[8][1], landmarks[8][2]), 10, (0, 255, 0), cv2.FILLED)
                    
            # Execute gesture if detected
            if gesture:
                self.execute_gesture(gesture)
                
            # Display gesture status and instructions
            gesture_status = f"Status: {gesture if gesture else 'Ready'}"
            cv2.putText(frame, gesture_status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            cv2.putText(frame, "Swipe LEFT/RIGHT with index finger", (10, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            cv2.putText(frame, "Press 'q' to quit", (10, 80), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            
            cv2.imshow("Gesture Control", frame)
            
            # Quit on 'q' press
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    controller = GestureController()
    controller.run()