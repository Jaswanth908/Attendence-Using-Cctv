from facenet_pytorch import MTCNN
import torch
import numpy as np
from .config import FACE_IMAGE_SIZE, MARGIN

class FaceDetector:
    def __init__(self, device=None):
        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
            
        print(f"Initializing MTCNN on {self.device}...")
        self.detector = MTCNN(
            image_size=FACE_IMAGE_SIZE, 
            margin=MARGIN, 
            keep_all=True, # Detect all faces in the frame
            device=self.device,
            post_process=False # Return unsquashed images
        )

    def detect(self, image):
        """
        Detect faces in an image.
        Returns:
            boxes: Bounding boxes of detected faces
            probs: Probabilities of detection
        """
        if image is None:
            return None, None
            
        try:
            boxes, probs = self.detector.detect(image)
            return boxes, probs
        except Exception as e:
            print(f"Error in face detection: {e}")
            return None, None

    def extract_face(self, image, box):
        """
        Extract and align face from the image based on bounding box.
        """
        # Note: facenet-pytorch's MTCNN can return cropped tensors directly 
        # but for consistent pipeline with custom logic we might just crop manually if needed.
        # However, for generating embeddings, it's easier to use the MTCNN forward pass or helper
        # to get specific crops.
        
        # Here we will use the detector to just get boxes, and let the Recognizer handle
        # the specific cropping/resizing if it needs a tensor, or we crop here.
        # Let's crop here for simplicity using standard text alignment logic if we had landmarks,
        # but for now standard crop from box.
        
        x1, y1, x2, y2 = [int(b) for b in box]
        
        # Clamp coordinates
        h, w, _ = image.shape
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(w, x2)
        y2 = min(h, y2)
        
        face_img = image[y1:y2, x1:x2]
        return face_img
