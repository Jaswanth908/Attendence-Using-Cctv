import cv2
from src.detection import FaceDetector
from src.recognition import FaceRecognizer
from src.database import Database
from src.preprocessing import preprocess_image
from src.config import CAMERA_ID

def register_user():
    name = input("Enter user name: ").strip()
    if not name:
        print("Name cannot be empty.")
        return

    # Initialize modules
    detector = FaceDetector()
    recognizer = FaceRecognizer()
    db = Database()

    cap = cv2.VideoCapture(CAMERA_ID)
    if not cap.isOpened():
        print("Error: Could not open camera.")
        return

    print("Position your face in the camera. Press 's' to save, 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Preprocess for display/detection
        # Optional: Apply preprocessing to viewing frame too?
        # Usually we preprocess the crop, but here we view raw.
        # Let's clean the frame for detection.
        
        display_frame = frame.copy()
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Detect faces to show visual feedback
        boxes, _ = detector.detect(rgb_frame)
        
        if boxes is not None:
            for box in boxes:
                x1, y1, x2, y2 = [int(b) for b in box]
                cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        cv2.imshow('Register User', display_frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('s'):
            if boxes is not None and len(boxes) > 0:
                # Take the largest face if multiple
                # (Simple heuristic: first one returned is usually fine, or max area)
                box = boxes[0]
                
                # Extract face
                face_img = detector.extract_face(rgb_frame, box)
                
                # Preprocess specific face crop (hist eq, etc)
                # Note: We apply equalize_histogram on the face crop or the whole image?
                # The plan said "preprocessing.py ... employed to enhance recognition accuracy".
                # Let's apply equalisation to the crop before embedding.
                # Actually, our `equalize_histogram` expects BGR/RGB full image logic.
                # Let's apply it to the face crop (converting to BGR if needed, but our crop is RGB)
                
                # Convert RGB crop to BGR for opencv-based preprocessing if needed,
                # but our preprocess uses YUV conversion so it expects BGR normally (opencv default).
                # `face_img` is RGB here.
                face_img_bgr = cv2.cvtColor(face_img, cv2.COLOR_RGB2BGR)
                enhanced_face = preprocess_image(face_img_bgr) # Returns BGR
                enhanced_face_rgb = cv2.cvtColor(enhanced_face, cv2.COLOR_BGR2RGB)

                # Get embedding
                embedding = recognizer.get_embedding(enhanced_face_rgb)
                
                if embedding is not None:
                    db.add_user(name, embedding)
                    print(f"User {name} registered!")
                    break
                else:
                    print("Failed to generate embedding.")
            else:
                print("No face detected. Try again.")
        
        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    db.close()

if __name__ == "__main__":
    register_user()
