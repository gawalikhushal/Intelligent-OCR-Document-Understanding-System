import fitz  # PyMuPDF
from PIL import Image
import io
import logging

logger = logging.getLogger(__name__)

def convert_pdf_to_images(pdf_path: str, dpi: int = 150):
    """
    Converts all pages of a PDF file into a list of PIL Images.
    
    Args:
        pdf_path (str): The absolute path to the PDF file.
        dpi (int): The resolution for the output images. Default is 150.
        
    Returns:
        list of tuple: A list of (page_number, PIL.Image) tuples.
    """
    try:
        logger.info(f"Opening PDF file: {pdf_path}")
        doc = fitz.open(pdf_path)
        images = []
        
        for page_num in range(len(doc)):
            logger.info(f"Converting page {page_num + 1}/{len(doc)}...")
            page = doc.load_page(page_num)
            
            # Render page to a pixmap (image)
            pix = page.get_pixmap(dpi=dpi)
            
            # Convert pixmap to bytes (PNG format)
            img_data = pix.tobytes("png")
            
            # Convert bytes to PIL Image
            img = Image.open(io.BytesIO(img_data)).convert("RGB")
            images.append((page_num + 1, img))
            
        logger.info(f"Successfully converted {len(images)} pages from PDF.")
        return images
    except Exception as e:
        logger.error(f"Error converting PDF to images: {str(e)}")
        raise e
