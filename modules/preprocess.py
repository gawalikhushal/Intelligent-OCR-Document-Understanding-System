import cv2
import numpy as np
import logging

logger = logging.getLogger(__name__)

class ImagePreprocessor:
    """
    Image preprocessing module using OpenCV for enhancing OCR quality.
    """
    
    @staticmethod
    def to_grayscale(image: np.ndarray) -> np.ndarray:
        """Converts a BGR image to grayscale."""
        if len(image.shape) == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return image.copy()
        
    @staticmethod
    def remove_noise(image: np.ndarray, method: str = "gaussian", kernel_size: int = 5) -> np.ndarray:
        """
        Removes noise from the image using Gaussian or Median blur.
        
        Args:
            image (np.ndarray): Input image.
            method (str): "gaussian" or "median".
            kernel_size (int): Blur kernel size (must be odd).
        """
        if kernel_size % 2 == 0:
            kernel_size += 1  # Ensure kernel size is odd
            
        if method == "gaussian":
            return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)
        elif method == "median":
            return cv2.medianBlur(image, kernel_size)
        else:
            logger.warning(f"Unknown noise removal method: {method}. Returning original.")
            return image.copy()
            
    @staticmethod
    def adaptive_threshold(image: np.ndarray, block_size: int = 11, c: int = 2) -> np.ndarray:
        """
        Applies adaptive thresholding to convert grayscale to binary (B&W).
        """
        # Ensure image is grayscale
        gray = ImagePreprocessor.to_grayscale(image)
        
        if block_size % 2 == 0:
            block_size += 1
            
        return cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block_size, c
        )
        
    @staticmethod
    def get_skew_angle(image: np.ndarray) -> float:
        """
        Detects the skew angle of the document image using Hough Line Transform.
        """
        gray = ImagePreprocessor.to_grayscale(image)
        
        # Apply edge detection
        edges = cv2.Canny(gray, 50, 150, apertureSize=3)
        
        # Detect lines
        lines = cv2.HoughLinesP(
            edges, 1, np.pi / 180, threshold=100, minLineLength=100, maxLineGap=10
        )
        
        if lines is None:
            return 0.0
            
        angles = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            if x1 == x2:
                continue
            angle = np.arctan2(y2 - y1, x2 - x1) * 180.0 / np.pi
            # Filter out extreme angles; we only deskew typical minor tilts
            if -45 < angle < 45:
                angles.append(angle)
                
        if not angles:
            return 0.0
            
        return float(np.median(angles))
        
    @staticmethod
    def rotate_image(image: np.ndarray, angle: float) -> np.ndarray:
        """Rotates the image by the given angle in degrees, filling empty areas with white."""
        if angle == 0.0:
            return image.copy()
            
        (h, w) = image.shape[:2]
        center = (w // 2, h // 2)
        
        # Get rotation matrix
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        
        # Determine the bounding box size of the rotated image to avoid cropping
        cos = np.abs(M[0, 0])
        sin = np.abs(M[0, 1])
        new_w = int((h * sin) + (w * cos))
        new_h = int((h * cos) + (w * sin))
        
        # Adjust the rotation matrix to take translation into account
        M[0, 2] += (new_w / 2) - center[0]
        M[1, 2] += (new_h / 2) - center[1]
        
        # Rotate image with white background
        return cv2.warpAffine(
            image, M, (new_w, new_h), flags=cv2.INTER_CUBIC, 
            borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255)
        )
        
    @staticmethod
    def deskew(image: np.ndarray) -> tuple[np.ndarray, float]:
        """Automatically detects and corrects skew in an image."""
        angle = ImagePreprocessor.get_skew_angle(image)
        rotated = ImagePreprocessor.rotate_image(image, angle)
        return rotated, angle
        
    @staticmethod
    def enhance_contrast(image: np.ndarray, method: str = "clahe") -> np.ndarray:
        """
        Enhances the image contrast using Histogram Equalization or CLAHE.
        """
        if len(image.shape) == 3:
            # For color images, convert to YCrCb space and enhance the Y channel
            ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
            channels = list(cv2.split(ycrcb))
            if method == "clahe":
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                channels[0] = clahe.apply(channels[0])
            else:
                channels[0] = cv2.equalizeHist(channels[0])
            
            enhanced_ycrcb = cv2.merge(channels)
            return cv2.cvtColor(enhanced_ycrcb, cv2.COLOR_YCrCb2BGR)
        else:
            # Grayscale image
            if method == "clahe":
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                return clahe.apply(image)
            else:
                return cv2.equalizeHist(image)
