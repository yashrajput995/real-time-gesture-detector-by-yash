import cv2
import mediapipe as mp
import numpy as np
from flask import Flask, render_template, Response, jsonify
import threading

app = Flask(__name__)

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
mp_drawing = mp.solutions.drawing_utils

# Global variable to store the latest gesture
current_gesture = "None"
lock = threading.Lock()

def count_fingers(hand_landmarks, handedness):
    landmarks = hand_landmarks.landmark
    fingers = []
    is_right = handedness.classification[0].label == 'Right'
    
    # Thumb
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
    
    # 4 Fingers
    tips = [mp_hands.HandLandmark.INDEX_FINGER_TIP, mp_hands.HandLandmark.MIDDLE_FINGER_TIP,
            mp_hands.HandLandmark.RING_FINGER_TIP, mp_hands.HandLandmark.PINKY_TIP]
    pips = [mp_hands.HandLandmark.INDEX_FINGER_PIP, mp_hands.HandLandmark.MIDDLE_FINGER_PIP,
            mp_hands.HandLandmark.RING_FINGER_PIP, mp_hands.HandLandmark.PINKY_PIP]
    
    for tip, pip in zip(tips, pips):
        if landmarks[tip].y < landmarks[pip].y:
            fingers.append(1)
        else:
            fingers.append(0)
    return fingers

def recognize_gesture(fingers):
    if fingers == [0, 0, 0, 0, 0]: return "Fist"
    elif fingers == [1, 1, 1, 1, 1]: return "Open Hand"
    elif fingers[1:] == [1, 1, 0, 0]: return "Peace Sign"
    elif fingers[1:] == [1, 0, 0, 0]: return "Pointing"
    elif fingers[1:] == [1, 0, 0, 1]: return "Rock On"
    elif fingers == [1, 0, 0, 0, 0]: return "Thumbs Up / Down"
    else: return "Unknown"

def generate_frames():
    global current_gesture
    cap = cv2.VideoCapture(0)
    
    while True:
        success, img = cap.read()
        if not success:
            break
            
        img = cv2.flip(img, 1)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = hands.process(img_rgb)
        
        detected_gesture = "None"
        
        if results.multi_hand_landmarks and results.multi_handedness:
            # We only evaluate the first detected hand for the gesture panel
            for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
                mp_drawing.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                    mp_drawing.DrawingSpec(color=(121, 22, 76), thickness=2, circle_radius=4),
                    mp_drawing.DrawingSpec(color=(250, 44, 250), thickness=2, circle_radius=2))
                
                fingers = count_fingers(hand_landmarks, handedness)
                detected_gesture = recognize_gesture(fingers)
                
                with lock:
                    current_gesture = detected_gesture
                    
                # To prevent flickering of multiple gestures when 2 hands are detected, just break 
                # or evaluate one. Here we process the first one found.
                break
        else:
            with lock:
                current_gesture = "None"
                
        # Encode frame
        ret, buffer = cv2.imencode('.jpg', img)
        frame = buffer.tobytes()
        
        # Yield multipart response
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
               
    cap.release()

@app.route('/')
def index():
    return render_template('index.html')
    
@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/gesture')
def get_gesture():
    with lock:
        return jsonify({'gesture': current_gesture})

if __name__ == '__main__':
    # Threaded ensures OpenCV video capturing runs in one thread, HTTP server runs in others
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
