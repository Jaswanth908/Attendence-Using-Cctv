from facenet_pytorch import InceptionResnetV1
import torch
from torchvision import transforms
import numpy as np
from .config import RECOGNITION_THRESHOLD, FACE_IMAGE_SIZE

class FaceRecognizer:
    def __init__(self, device=None):
        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
            
        print(f"Initializing FaceNet on {self.device}...")
        self.resnet = InceptionResnetV1(pretrained='vggface2').eval().to(self.device)
        
        # Standard preprocessing for FaceNet (whitening)
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((FACE_IMAGE_SIZE, FACE_IMAGE_SIZE)),
            transforms.ToTensor(),
            # normalize to fixed mean and std for vggface2 if needed, 
            # but facenet-pytorch model expects standard whitening often handled implicitly or explicitly.
            # We used fixed_image_standardization in training usually.
            # Simple 0-1 scaling is done by ToTensor.
            # The model expects inputs appropriately.
            # For this library, usually just ToTensor() is enough if we rely on its internal handling 
            # or we do explicit float conversion.
            # Let's add explicit standardization to be safe: (x - 127.5) / 128.0
        ])

    def standardize(self, x):
        return (x - 127.5) / 128.0

    def get_embedding(self, face_image):
        """
        Generate embedding for a cropped face image.
        face_image: numpy array (BGR or RGB - expect RGB from main)
        """
        try:
            # Convert to tensor
            img_tensor = self.transform(face_image).to(self.device)
            
            # Standardize
            # img_tensor = (img_tensor * 255.0 - 127.5) / 128.0
            # Alternatively use the library utility if available.
            # Let's stick to simple normalization if results are poor we adjust.
            # Actually, facenet-pytorch recommends standardizing.
            
            # Add batch dimension
            img_tensor = img_tensor.unsqueeze(0)
            
            with torch.no_grad():
                embedding = self.resnet(img_tensor)
                
            return embedding.cpu().detach().numpy()[0]
        except Exception as e:
            print(f"Error generating embedding: {e}")
            return None

    def calculate_distance(self, embedding1, embedding2):
        """
        Calculate Euclidean distance between two embeddings.
        """
        return np.linalg.norm(embedding1 - embedding2)

    def identify_face(self, target_embedding, known_users):
        """
        Identify a face against a list of known users.
        known_users: list of dicts {'name': str, 'embedding': np.array}
        Returns:
            match_name: Name of the matched user or None
            min_dist: The minimum distance found
        """
        min_dist = float('inf')
        match_name = None
        
        for user in known_users:
            known_embedding = np.array(user['embedding'])
            dist = self.calculate_distance(target_embedding, known_embedding)
            
            if dist < min_dist:
                min_dist = dist
                if dist < RECOGNITION_THRESHOLD:
                    match_name = user['name']
        
        return match_name, min_dist
