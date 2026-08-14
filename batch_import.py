import cv2
import os
import glob
from src.detection import FaceDetector
from src.recognition import FaceRecognizer
from src.database import Database
from src.preprocessing import preprocess_image

IMPORT_DIR = r"C:\Users\sidda\Downloads\Edunet\IEEE_Papers\Datasets"

def batch_import():
    if not os.path.exists(IMPORT_DIR):
        os.makedirs(IMPORT_DIR)
        print(f"Created directory '{IMPORT_DIR}'. Please put images there.")
        return

    # Gather images
    # Supports:
    # 1. to_import/Name.jpg
    # 2. to_import/Name/image.jpg
    
    files = glob.glob(os.path.join(IMPORT_DIR, '**', '*.*'), recursive=True)
    images_to_process = []
    
    valid_exts = ['.jpg', '.jpeg', '.png', '.bmp']
    
    for f in files:
        if os.path.isdir(f):
            continue
        ext = os.path.splitext(f)[1].lower()
        if ext not in valid_exts:
            continue
            
        # Determine Name
        # If in subdirectory, use subdir name. Else use filename.
        rel_path = os.path.relpath(f, IMPORT_DIR)
        parts = rel_path.split(os.sep)
        
        if len(parts) > 1:
            name = parts[0] # Subdirectory name
        else:
            name = os.path.splitext(parts[0])[0] # Filename without ext
            
        images_to_process.append((name, f))
    
    if not images_to_process:
        print(f"No images found in '{IMPORT_DIR}'.")
        print("Structure your images as:")
        print(f"  - {IMPORT_DIR}/PersonName.jpg")
        print(f"  - {IMPORT_DIR}/PersonName/photo.jpg")
        return

    print(f"Found {len(images_to_process)} images. Starting import...")

    # Initialize
    db = Database()
    detector = FaceDetector()
    recognizer = FaceRecognizer()
    
    success_count = 0
    
    for name, filepath in images_to_process:
        print(f"Processing {name} ({os.path.basename(filepath)})...", end=" ")
        
        try:
            image = cv2.imread(filepath)
            if image is None:
                print("Failed to load image.")
                continue
                
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Detect
            boxes, _ = detector.detect(rgb_image)
            
            if boxes is None or len(boxes) == 0:
                print("No face detected.")
                continue
                
            # Use largest face
            # Calculate areas
            areas = [(b[2]-b[0]) * (b[3]-b[1]) for b in boxes]
            max_idx = areas.index(max(areas))
            box = boxes[max_idx]
            
            # Extract
            face_img = detector.extract_face(rgb_image, box)
            
            # Preprocess (BGR expected for preprocessing, convert back for recognition)
            face_img_bgr = cv2.cvtColor(face_img, cv2.COLOR_RGB2BGR)
            enhanced_face = preprocess_image(face_img_bgr)
            enhanced_face_rgb = cv2.cvtColor(enhanced_face, cv2.COLOR_BGR2RGB)
            
            # Embed
            embedding = recognizer.get_embedding(enhanced_face_rgb)
            
            if embedding is not None:
                db.add_user(name, embedding)
                print("Done.")
                success_count += 1
            else:
                print("Failed to generate embedding.")
                
        except Exception as e:
            print(f"Error: {e}")

    print(f"\nImport finished. Successfully added {success_count} users.")
    db.close()

if __name__ == "__main__":
    batch_import()
