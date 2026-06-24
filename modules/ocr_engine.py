import cv2
import numpy as np
from PIL import Image
import logging
import torch

logger = logging.getLogger(__name__)

# Try to import PaddleOCR and EasyOCR, handle import errors gracefully
PADDLEOCR_AVAILABLE = False
try:
    from paddleocr import PaddleOCR
    PADDLEOCR_AVAILABLE = True
except ImportError:
    logger.warning("PaddleOCR is not installed. PaddleOCR engine will be unavailable.")

EASYOCR_AVAILABLE = False
try:
    import easyocr
    EASYOCR_AVAILABLE = True
except ImportError:
    logger.warning("EasyOCR is not installed. EasyOCR engine will be unavailable.")

class OCREngine:
    """
    Unified OCR extraction module supporting PaddleOCR, EasyOCR, and TrOCR.
    """
    def __init__(self, engine_name: str = "easyocr"):
        self.engine_name = engine_name.lower()
        self.easy_reader = None
        self.paddle_ocr = None
        self.trocr_processor = None
        self.trocr_model = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        logger.info(f"Initializing OCR Engine: {engine_name} on device: {self.device}")
        self._initialize_engine()

    def _initialize_engine(self):
        if self.engine_name == "paddleocr":
            if not PADDLEOCR_AVAILABLE:
                raise ImportError("PaddleOCR package is not installed. Please install paddlepaddle and paddleocr.")
            # Initialize PaddleOCR on CPU/GPU
            self.paddle_ocr = PaddleOCR(use_angle_cls=True, lang="en", show_log=False, use_gpu=(self.device == "cuda"))
            
        elif self.engine_name == "easyocr":
            if not EASYOCR_AVAILABLE:
                raise ImportError("EasyOCR package is not installed. Please install easyocr.")
            # Initialize EasyOCR Reader
            self.easy_reader = easyocr.Reader(["en"], gpu=(self.device == "cuda"))
            
        elif self.engine_name == "trocr":
            # Lazy load transformers for TrOCR to save memory if not used
            from transformers import TrOCRProcessor, VisionEncoderDecoderModel
            logger.info("Loading TrOCR model (microsoft/trocr-base-printed)...")
            self.trocr_processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-printed")
            self.trocr_model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-printed").to(self.device)
            
        else:
            raise ValueError(f"Unsupported OCR engine: {self.engine_name}")

    def extract_text(self, image: np.ndarray) -> dict:
        """
        Extracts text, confidence scores, and bounding boxes from an image.
        
        Args:
            image (np.ndarray): OpenCV image (BGR).
            
        Returns:
            dict: {
                "text": "Extracted text content...",
                "confidence": 0.95,
                "bounding_boxes": [
                    {"text": "...", "confidence": 0.95, "box": [[x1, y1], [x2, y2], [x3, y3], [x4, y4]]}
                ]
            }
        """
        if self.engine_name == "paddleocr":
            return self._extract_paddleocr(image)
        elif self.engine_name == "easyocr":
            return self._extract_easyocr(image)
        elif self.engine_name == "trocr":
            return self._extract_trocr(image)
            
    def _extract_paddleocr(self, image: np.ndarray) -> dict:
        try:
            # PaddleOCR expects BGR format
            result = self.paddle_ocr.ocr(image, cls=True)
            
            # If no text detected
            if not result or not result[0]:
                return {"text": "", "confidence": 0.0, "bounding_boxes": []}
                
            text_lines = []
            bounding_boxes = []
            confidences = []
            
            for line in result[0]:
                box = line[0]  # List of 4 points [[x, y], [x, y], [x, y], [x, y]]
                text, conf = line[1]
                
                text_lines.append(text)
                confidences.append(conf)
                bounding_boxes.append({
                    "text": text,
                    "confidence": float(conf),
                    "box": [[int(pt[0]), int(pt[1])] for pt in box]
                })
                
            overall_text = "\n".join(text_lines)
            avg_confidence = float(np.mean(confidences)) if confidences else 0.0
            
            return {
                "text": overall_text,
                "confidence": avg_confidence,
                "bounding_boxes": bounding_boxes
            }
        except Exception as e:
            logger.error(f"PaddleOCR extraction failed: {str(e)}")
            raise e

    def _extract_easyocr(self, image: np.ndarray) -> dict:
        try:
            # EasyOCR can take numpy array directly
            result = self.easy_reader.readtext(image)
            
            if not result:
                return {"text": "", "confidence": 0.0, "bounding_boxes": []}
                
            text_lines = []
            bounding_boxes = []
            confidences = []
            
            for (box, text, conf) in result:
                # box is list of 4 lists of coordinates [[x,y], [x,y], ...]
                text_lines.append(text)
                confidences.append(conf)
                bounding_boxes.append({
                    "text": text,
                    "confidence": float(conf),
                    "box": [[int(pt[0]), int(pt[1])] for pt in box]
                })
                
            overall_text = " ".join(text_lines)  # EasyOCR splits a lot, join with space or newline
            # Better reconstruction: group bounding boxes into lines by checking Y coordinate
            overall_text = self._reconstruct_text_by_lines(bounding_boxes)
            avg_confidence = float(np.mean(confidences)) if confidences else 0.0
            
            return {
                "text": overall_text,
                "confidence": avg_confidence,
                "bounding_boxes": bounding_boxes
            }
        except Exception as e:
            logger.error(f"EasyOCR extraction failed: {str(e)}")
            raise e

    def _extract_trocr(self, image: np.ndarray) -> dict:
        """
        Extracts text using TrOCR by segmenting the document into lines using OpenCV contour analysis.
        """
        try:
            # Segment lines
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            # Thresholding
            _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            
            # Dilate horizontally to group text lines
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 5))
            dilated = cv2.dilate(thresh, kernel, iterations=1)
            
            # Find contours
            contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            line_boxes = []
            for contour in contours:
                x, y, w, h = cv2.boundingRect(contour)
                # Filter noise based on size
                if w > 20 and h > 10:
                    line_boxes.append((x, y, w, h))
            
            # Sort top-to-bottom
            line_boxes = sorted(line_boxes, key=lambda b: b[1])
            
            text_lines = []
            bounding_boxes = []
            
            for x, y, w, h in line_boxes:
                # Crop line image
                line_img = image[y:y+h, x:x+w]
                
                # Convert to PIL Image for TrOCR
                pil_img = Image.fromarray(cv2.cvtColor(line_img, cv2.COLOR_BGR2RGB))
                
                # Run TrOCR
                pixel_values = self.trocr_processor(images=pil_img, return_tensors="pt").pixel_values.to(self.device)
                generated_ids = self.trocr_model.generate(pixel_values)
                text = self.trocr_processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
                
                if text.strip():
                    text_lines.append(text)
                    # Define 4-point bounding box
                    box = [[x, y], [x+w, y], [x+w, y+h], [x, y+h]]
                    bounding_boxes.append({
                        "text": text,
                        "confidence": 0.90,  # TrOCR doesn't output straightforward sequence confidence easily
                        "box": box
                    })
                    
            overall_text = "\n".join(text_lines)
            
            return {
                "text": overall_text,
                "confidence": 0.90,
                "bounding_boxes": bounding_boxes
            }
        except Exception as e:
            logger.error(f"TrOCR extraction failed: {str(e)}")
            raise e

    def _reconstruct_text_by_lines(self, bounding_boxes: list, y_threshold: int = 15) -> str:
        """Groups bounding boxes into text lines based on their Y coordinates to preserve reading order."""
        if not bounding_boxes:
            return ""
            
        # Sort by Y-coordinate of top-left corner
        sorted_boxes = sorted(bounding_boxes, key=lambda b: b["box"][0][1])
        
        lines = []
        current_line = []
        current_y = sorted_boxes[0]["box"][0][1]
        
        for box in sorted_boxes:
            box_y = box["box"][0][1]
            if abs(box_y - current_y) <= y_threshold:
                current_line.append(box)
            else:
                # Sort the current line horizontally (by X-coordinate)
                current_line = sorted(current_line, key=lambda b: b["box"][0][0])
                lines.append(" ".join([b["text"] for b in current_line]))
                current_line = [box]
                current_y = box_y
                
        if current_line:
            current_line = sorted(current_line, key=lambda b: b["box"][0][0])
            lines.append(" ".join([b["text"] for b in current_line]))
            
        return "\n".join(lines)

    @staticmethod
    def draw_bounding_boxes(image: np.ndarray, bounding_boxes: list) -> np.ndarray:
        """Draws bounding boxes and labels on the image for visualization."""
        vis_image = image.copy()
        for item in bounding_boxes:
            box = item["box"]
            text = item["text"]
            
            # Convert box format to numpy points
            pts = np.array(box, dtype=np.int32)
            pts = pts.reshape((-1, 1, 2))
            
            # Draw polygon
            cv2.polylines(vis_image, [pts], isClosed=True, color=(0, 0, 255), thickness=2)
            
            # Put text label above the box
            x, y = box[0][0], box[0][1]
            cv2.putText(
                vis_image, text[:15], (x, max(15, y - 5)), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1, cv2.LINE_AA
            )
            
        return vis_image
