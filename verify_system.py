import sys
import numpy as np
import cv2
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("Verifier")

def test_imports():
    logger.info("Testing module imports...")
    try:
        import fitz
        logger.info("✅ PyMuPDF (fitz) imported successfully.")
    except ImportError as e:
        logger.error(f"❌ PyMuPDF import failed: {e}")
        
    try:
        import torch
        logger.info(f"✅ PyTorch imported successfully. Version: {torch.__version__}, CUDA: {torch.cuda.is_available()}")
    except ImportError as e:
        logger.error(f"❌ PyTorch import failed: {e}")
        
    try:
        import cv2
        logger.info(f"✅ OpenCV (cv2) imported successfully. Version: {cv2.__version__}")
    except ImportError as e:
        logger.error(f"❌ OpenCV import failed: {e}")
        
    try:
        import transformers
        logger.info(f"✅ Transformers imported successfully. Version: {transformers.__version__}")
    except ImportError as e:
        logger.error(f"❌ Transformers import failed: {e}")

def test_preprocessing():
    logger.info("Testing Preprocessing pipeline...")
    from modules.preprocess import ImagePreprocessor
    
    # Create a dummy image (white background with a black square)
    img = np.ones((400, 400, 3), dtype=np.uint8) * 255
    cv2.rectangle(img, (100, 100), (300, 300), (0, 0, 0), -1)
    
    # Test grayscale
    gray = ImagePreprocessor.to_grayscale(img)
    assert len(gray.shape) == 2, "Grayscale conversion failed"
    logger.info("✅ Grayscale conversion verified.")
    
    # Test blur
    blurred = ImagePreprocessor.remove_noise(gray, "gaussian", 5)
    assert blurred.shape == gray.shape, "Noise removal output shape mismatch"
    logger.info("✅ Noise removal verified.")
    
    # Test threshold
    thresh = ImagePreprocessor.adaptive_threshold(gray)
    assert thresh.shape == gray.shape, "Adaptive thresholding shape mismatch"
    logger.info("✅ Adaptive thresholding verified.")
    
    # Test rotate
    rotated = ImagePreprocessor.rotate_image(img, 15)
    assert rotated.shape[0] > img.shape[0], "Rotation bounding box logic failed"
    logger.info("✅ Image rotation verified.")

def test_validation():
    logger.info("Testing Data Validation patterns...")
    from modules.validator import DataValidator
    
    # Test Email
    assert DataValidator.validate_email("user@example.com") == True
    assert DataValidator.validate_email("invalid-email") == False
    logger.info("✅ Email validation verified.")
    
    # Test Phone
    assert DataValidator.validate_phone("+919876543210") == True
    assert DataValidator.validate_phone("9876543210") == True
    assert DataValidator.validate_phone("5551234567") == False  # Not starting with 6-9
    logger.info("✅ Phone validation verified.")
    
    # Test PAN
    assert DataValidator.validate_pan("ABCDE1234F") == True
    assert DataValidator.validate_pan("abcde1234f") == True  # Case insensitivity
    assert DataValidator.validate_pan("ABC1234F") == False
    logger.info("✅ PAN validation verified.")
    
    # Test Aadhaar
    assert DataValidator.validate_aadhaar("1234 5678 9012") == True
    assert DataValidator.validate_aadhaar("1234-5678-9012") == True
    assert DataValidator.validate_aadhaar("12345678901") == False  # 11 digits
    logger.info("✅ Aadhaar validation verified.")
    
    # Test GST
    assert DataValidator.validate_gstin("22AAAAA1111A1Z1") == True
    assert DataValidator.validate_gstin("22AAAAA1111A1A1") == False  # Missing default 'Z'
    logger.info("✅ GST validation verified.")
    
    # Test Date
    assert DataValidator.validate_date("24-06-2026") == True
    assert DataValidator.validate_date("2026/06/24") == True
    assert DataValidator.validate_date("not-a-date") == False
    logger.info("✅ Date validation verified.")
    
    # Test Amount
    valid, val = DataValidator.validate_amount("Rs. 12,345.50/-")
    assert valid == True and val == 12345.50
    logger.info("✅ Amount parsing verified.")

def test_qa_chunking():
    logger.info("Testing QA Engine text splitting...")
    # Mock LLMProcessor
    class DummyLLM:
        pass
    from modules.qa_engine import DocumentQAEngine
    
    qa = DocumentQAEngine(llm_processor=DummyLLM())
    sample_text = " ".join([f"word{i}" for i in range(200)])
    chunks = qa._split_text(sample_text, chunk_size=100, chunk_overlap=20)
    assert len(chunks) > 1, "Text splitting failed to produce multiple chunks"
    logger.info(f"✅ Text splitting verified. Sample text split into {len(chunks)} chunks.")

if __name__ == "__main__":
    logger.info("Starting Intelligent OCR Verifier...")
    test_imports()
    test_preprocessing()
    test_validation()
    test_qa_chunking()
    logger.info("🎉 All checks passed successfully!")
