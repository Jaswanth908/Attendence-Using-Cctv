import cv2
import time
from src.detection import FaceDetector
from src.recognition import FaceRecognizer
from src.database import Database
from src.preprocessing import preprocess_image
from src.config import (
    CAMERA_ID, FONT_SCALE, FONT_THICKNESS, 
    TEXT_COLOR, UNKNOWN_COLOR
)

def main():
    # Initialize
    db = Database()
    detector = FaceDetector()
    recognizer = FaceRecognizer()

    # Load known faces
    print("Loading known faces...")
    known_users = db.get_all_users()
    print(f"Loaded {len(known_users)} users.")

    cap = cv2.VideoCapture(CAMERA_ID)
    if not cap.isOpened():
        print("Cannot open camera")
        return

    print("Starting AutoFace System...")
    print("Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Convert to RGB for detector
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Detect
        boxes, _ = detector.detect(rgb_frame)

        if boxes is not None:
            for box in boxes:
                x1, y1, x2, y2 = [int(b) for b in box]
                
                # Extract and Preprocess
                # 1. Crop
                face_img = detector.extract_face(rgb_frame, box)
                
                # 2. Preprocess (Enhancement)
                # Convert to BGR for our specific preprocessing func which expects BGR
                face_img_bgr = cv2.cvtColor(face_img, cv2.COLOR_RGB2BGR)
                enhanced_face = preprocess_image(face_img_bgr)
                # Convert back to RGB for FaceNet
                enhanced_face_rgb = cv2.cvtColor(enhanced_face, cv2.COLOR_BGR2RGB)
                
                # 3. Embedding
                target_embedding = recognizer.get_embedding(enhanced_face_rgb)
                
                if target_embedding is not None:
                    # 4. Recognize
                    name, dist = recognizer.identify_face(target_embedding, known_users)
                    
                    # 5. UI & Logic
                    if name:
                        # Recognized
                        color = TEXT_COLOR
                        label = name
                        
                        # Log Attendance
                        db.log_attendance(next(u['id'] for u in known_users if u['name'] == name), dist)
                    else:
                        # Unknown
                        color = UNKNOWN_COLOR
                        label = "Unknown"

                    # Draw Box
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    
                    # Draw Label
                    # Place text above box
                    cv2.putText(frame, label, (x1, y1 - 10), 
                                cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, color, FONT_THICKNESS)

        # Show frame
        cv2.imshow('AutoFace Attendance System', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    db.close()

if __name__ == "__main__":
    main()
