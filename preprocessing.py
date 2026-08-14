import cv2
import numpy as np

def equalize_histogram(image):
    """
    Apply histogram equalization to specific channels to improve contrast.
    For color images, it's best to apply to the V channel in HSV or L channel in LAB.
    """
    if image is None:
        return None
        
    # Convert to YUV color space
    img_yuv = cv2.cvtColor(image, cv2.COLOR_BGR2YUV)
    
    # Equalize the histogram of the Y channel
    img_yuv[:,:,0] = cv2.equalizeHist(img_yuv[:,:,0])
    
    # Convert the YUV image back to RGB format
    img_output = cv2.cvtColor(img_yuv, cv2.COLOR_YUV2BGR)
    
    return img_output

def preprocess_image(image):
    """
    Main preprocessing pipeline.
    """
    # 1. Histogram Equalization for lighting invariance
    enhanced_image = equalize_histogram(image)
    
    return enhanced_image
