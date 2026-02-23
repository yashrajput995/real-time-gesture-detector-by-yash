import cv2
import mediapipe as mp
import numpy as np

# Initialize MediaPipe Hands module
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)


mp_drawing = mp.solutions.drawing_utils

def count_fingers(hand_landmarks, handedness):
   
    landmarks = hand_landmarks.landmark
    
   
    fingers = []
    
    
    is_right = handedness.classification[0].label == 'Right'
    
    
    if is_right:
        if landmarks[mp_hands.HandLandmark.THUMB_TIP].x < landmarks[mp_hands.HandLandmark.THUMB_IP].x:
            fingers.append(1)
        else:
            fingers.append(0)
    else:
        if landmarks[mp_hands.HandLandmark.THUMB_TIP].x > landmarks[mp_hands.HandLandmark.THUMB_IP].x:
            fingers.append(1)
        else:
            fingers.append(0)
    
   
    tips = [
        mp_hands.HandLandmark.INDEX_FINGER_TIP,
        mp_hands.HandLandmark.MIDDLE_FINGER_TIP,
        mp_hands.HandLandmark.RING_FINGER_TIP,
        mp_hands.HandLandmark.PINKY_TIP
    ]
    pips = [
        mp_hands.HandLandmark.INDEX_FINGER_PIP,
        mp_hands.HandLandmark.MIDDLE_FINGER_PIP,
        mp_hands.HandLandmark.RING_FINGER_PIP,
        mp_hands.HandLandmark.PINKY_PIP
    ]
    
    for tip, pip in zip(tips, pips):
      
        if landmarks[tip].y < landmarks[pip].y:
            fingers.append(1)
        else:
            fingers.append(0)
            
    return fingers

def recognize_gesture(fingers):
   
    if fingers == [0, 0, 0, 0, 0]:
        return "Fist"
    elif fingers == [1, 1, 1, 1, 1]:
        return "Open Hand"
    elif fingers[1:] == [1, 1, 0, 0]:
        return "Peace Sign"
    elif fingers[1:] == [1, 0, 0, 0]:
        return "Pointing"
    elif fingers[1:] == [1, 0, 0, 1]:
        return "Rock On"
    elif fingers == [1, 0, 0, 0, 0]:
        return "Thumbs Up / Down"
    else:
        return "Unknown"

def main():
   
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return
        
    print("Starting real-time gesture detector. Press 'q' to quit.")
    
    while True:
        success, img = cap.read()
        if not success:
            print("Failed to grab frame")
            break
            
      
        img = cv2.flip(img, 1)
        
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        results = hands.process(img_rgb)
        
       
        if results.multi_hand_landmarks and results.multi_handedness:
            for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
                mp_drawing.draw_landmarks(
                    img, 
                    hand_landmarks, 
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing.DrawingSpec(color=(121, 22, 76), thickness=2, circle_radius=4),
                    mp_drawing.DrawingSpec(color=(250, 44, 250), thickness=2, circle_radius=2)
                )
                
                fingers = count_fingers(hand_landmarks, handedness)
                
                
                gesture = recognize_gesture(fingers)
                
               
                h, w, c = img.shape
                cx, cy = int(hand_landmarks.landmark[0].x * w), int(hand_landmarks.landmark[0].y * h)
                
                
                cv2.rectangle(img, (cx - 10, cy - 60), (cx + 150, cy - 20), (0, 0, 0), cv2.FILLED)
                
               
                cv2.putText(img, gesture, (cx, cy - 30), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
                
       
        cv2.imshow("Real-Time Gesture Detector", img)
        
       
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
