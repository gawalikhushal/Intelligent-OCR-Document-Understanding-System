import streamlit as st
import cv2
import numpy as np
from PIL import Image
import os
import json
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Import custom modules
from utils.pdf_converter import convert_pdf_to_images
from modules.preprocess import ImagePreprocessor
from modules.ocr_engine import OCREngine, PADDLEOCR_AVAILABLE, EASYOCR_AVAILABLE
from modules.validator import DataValidator
from utils.json_export import export_to_json, export_to_csv

# Page configuration
st.set_page_config(
    page_title="Intelligent OCR System",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ----------------- Custom Styling -----------------
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        color: #1E3A8A;
        font-weight: 700;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #4B5563;
        margin-bottom: 2rem;
    }
    .metric-container {
        background-color: #F3F4F6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 5px solid #2563EB;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: #F9FAFB;
        border-radius: 4px 4px 0px 0px;
        gap: 1px;
        padding-top: 10px;
        padding-bottom: 10px;
    }
    .stTabs [aria-selected="true"] {
        background-color: #EFF6FF;
        border-bottom: 2px solid #2563EB;
    }
</style>
""", unsafe_allow_html=True)

# ----------------- Lazy Load LLM & QA -----------------
@st.cache_resource
def get_llm_processor(model_id: str):
    from modules.llm_processor import LLMProcessor
    return LLMProcessor(model_id=model_id)

@st.cache_resource
def get_qa_engine(_llm_processor):
    from modules.qa_engine import DocumentQAEngine
    return DocumentQAEngine(llm_processor=_llm_processor)

# ----------------- Session State Init -----------------
if "ocr_results" not in st.session_state:
    st.session_state.ocr_results = None
if "corrected_text" not in st.session_state:
    st.session_state.corrected_text = None
if "extracted_json" not in st.session_state:
    st.session_state.extracted_json = None
if "doc_type_info" not in st.session_state:
    st.session_state.doc_type_info = None
if "validation_results" not in st.session_state:
    st.session_state.validation_results = None
if "qa_chat_history" not in st.session_state:
    st.session_state.qa_chat_history = []
if "last_processed_file" not in st.session_state:
    st.session_state.last_processed_file = None
if "last_processed_page" not in st.session_state:
    st.session_state.last_processed_page = None

# Header
st.markdown('<div class="main-header">🔍 Intelligent OCR & Document Understanding System</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Extract, correct, classify, validate, and query document information using open-source technologies.</div>', unsafe_allow_html=True)

# ----------------- Sidebar Controls -----------------
st.sidebar.header("📁 Document Source")
uploaded_file = st.sidebar.file_uploader(
    "Upload Document Image or PDF", 
    type=["png", "jpg", "jpeg", "pdf"]
)

# Active engines list
available_ocr = []
if PADDLEOCR_AVAILABLE:
    available_ocr.append("PaddleOCR")
if EASYOCR_AVAILABLE:
    available_ocr.append("EasyOCR")
available_ocr.append("TrOCR")

st.sidebar.markdown("---")
st.sidebar.header("⚙️ OCR & LLM Engine Settings")
selected_ocr = st.sidebar.selectbox("Select OCR Engine", available_ocr, index=0)

selected_llm_size = st.sidebar.selectbox(
    "Select Qwen2.5-Instruct LLM Model Size",
    ["Qwen2.5-0.5B-Instruct (Recommended for CPU/8GB RAM)", "Qwen2.5-1.5B-Instruct (Requires ~3GB RAM)"],
    index=0
)
model_id = "Qwen/Qwen2.5-0.5B-Instruct" if "0.5B" in selected_llm_size else "Qwen/Qwen2.5-1.5B-Instruct"

# OpenCV Preprocessing Settings
st.sidebar.markdown("---")
st.sidebar.header("🎨 OpenCV Preprocessing")
apply_grayscale = st.sidebar.checkbox("Convert to Grayscale", value=True)
noise_removal_method = st.sidebar.selectbox("Noise Removal", ["None", "Gaussian Blur", "Median Blur"], index=1)
blur_kernel = st.sidebar.slider("Blur Kernel Size", min_value=3, max_value=11, value=5, step=2)

apply_threshold = st.sidebar.checkbox("Apply Adaptive Thresholding", value=False)
threshold_block_size = st.sidebar.slider("Threshold Block Size", min_value=3, max_value=25, value=11, step=2)
threshold_c = st.sidebar.slider("Threshold Constant C", min_value=-5, max_value=15, value=2)

apply_deskew = st.sidebar.checkbox("Auto-Deskew Document", value=True)
apply_contrast = st.sidebar.checkbox("Enhance Contrast (CLAHE)", value=True)

# ----------------- Handle File Upload & Processing -----------------
pages = []
selected_page = 1

if uploaded_file is not None:
    file_details = {"FileName": uploaded_file.name, "FileType": uploaded_file.type, "FileSize": uploaded_file.size}
    file_ext = os.path.splitext(uploaded_file.name)[1].lower()
    
    # Check if file has changed
    file_id = f"{uploaded_file.name}_{uploaded_file.size}"
    if st.session_state.last_processed_file != file_id:
        # Reset state for new file
        st.session_state.ocr_results = None
        st.session_state.corrected_text = None
        st.session_state.extracted_json = None
        st.session_state.doc_type_info = None
        st.session_state.validation_results = None
        st.session_state.qa_chat_history = []
        st.session_state.last_processed_file = file_id
        st.session_state.last_processed_page = None

    # Load file
    if file_ext == ".pdf":
        # Convert PDF to images
        # Save temp file
        os.makedirs("temp", exist_ok=True)
        temp_pdf_path = os.path.join("temp", uploaded_file.name)
        with open(temp_pdf_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        pages = convert_pdf_to_images(temp_pdf_path, dpi=150)
        
        if len(pages) > 1:
            selected_page = st.sidebar.selectbox(
                f"Select Page (Total {len(pages)})", 
                range(1, len(pages) + 1),
                index=0
            )
            # Reset page level session variables if page changed
            if st.session_state.last_processed_page != selected_page:
                st.session_state.ocr_results = None
                st.session_state.corrected_text = None
                st.session_state.extracted_json = None
                st.session_state.doc_type_info = None
                st.session_state.validation_results = None
                st.session_state.qa_chat_history = []
                st.session_state.last_processed_page = selected_page
                
        pil_image = pages[selected_page - 1][1]
    else:
        # Image
        pil_image = Image.open(uploaded_file).convert("RGB")
        
    # Convert PIL to cv2 (BGR)
    img_bgr = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
    
    # ----------------- Preprocessing Pipeline -----------------
    preprocessed_img = img_bgr.copy()
    skew_angle = 0.0
    
    if apply_deskew:
        preprocessed_img, skew_angle = ImagePreprocessor.deskew(preprocessed_img)
        
    if apply_grayscale:
        preprocessed_img = ImagePreprocessor.to_grayscale(preprocessed_img)
        
    if noise_removal_method == "Gaussian Blur":
        preprocessed_img = ImagePreprocessor.remove_noise(preprocessed_img, "gaussian", blur_kernel)
    elif noise_removal_method == "Median Blur":
        preprocessed_img = ImagePreprocessor.remove_noise(preprocessed_img, "median", blur_kernel)
        
    if apply_contrast:
        preprocessed_img = ImagePreprocessor.enhance_contrast(preprocessed_img, "clahe")
        
    if apply_threshold:
        preprocessed_img = ImagePreprocessor.adaptive_threshold(preprocessed_img, threshold_block_size, threshold_c)

    # Convert back for display
    if len(preprocessed_img.shape) == 2:
        preprocessed_display = cv2.cvtColor(preprocessed_img, cv2.COLOR_GRAY2RGB)
    else:
        preprocessed_display = cv2.cvtColor(preprocessed_img, cv2.COLOR_BGR2RGB)
        
    original_display = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    # ----------------- Action Button -----------------
    st.sidebar.markdown("---")
    run_button = st.sidebar.button("🚀 Analyze Document", use_container_width=True)

    if run_button:
        with st.spinner("Initializing models and starting analysis..."):
            # 1. Load LLM Processor
            llm_proc = get_llm_processor(model_id)
            
            # 2. Run OCR Engine
            st.toast("Running OCR text extraction...", icon="🔍")
            ocr_eng = OCREngine(engine_name=selected_ocr)
            # Ensure OCR runs on preprocessed BGR image
            # If preprocessed image is grayscale, convert to BGR for OCR engines that expect color channels
            ocr_input = preprocessed_img.copy()
            if len(ocr_input.shape) == 2:
                ocr_input = cv2.cvtColor(ocr_input, cv2.COLOR_GRAY2BGR)
                
            ocr_res = ocr_eng.extract_text(ocr_input)
            st.session_state.ocr_results = ocr_res
            
            # 3. LLM OCR Correction
            st.toast("Correcting OCR errors...", icon="✏️")
            corrected = llm_proc.correct_ocr_text(ocr_res["text"])
            st.session_state.corrected_text = corrected
            
            # 4. LLM Classification
            st.toast("Classifying document type...", icon="🏷️")
            from modules.classifier import DocumentClassifier
            classifier = DocumentClassifier(llm_proc)
            doc_type = classifier.classify_document(corrected)
            st.session_state.doc_type_info = doc_type
            
            # 5. LLM Structured Extraction
            st.toast("Extracting structured information...", icon="📋")
            extracted = llm_proc.extract_structured_data(corrected)
            st.session_state.extracted_json = extracted
            
            # 6. Data Validation
            st.toast("Validating extracted fields...", icon="✅")
            validator = DataValidator()
            validation = validator.validate_all(extracted)
            st.session_state.validation_results = validation
            
            # 7. RAG Ingestion
            st.toast("Ingesting text into QA system...", icon="🧠")
            qa_eng = get_qa_engine(llm_proc)
            qa_eng.ingest_text(corrected)
            st.session_state.qa_chat_history = []  # Clear chat on new analysis
            
            st.success("Analysis complete!")

    # ----------------- Dashboard Layout (Tabs) -----------------
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "🖼️ Document Preview",
        "📄 OCR Text Extraction",
        "✏️ OCR Correction",
        "📊 Structured JSON",
        "✅ Data Validation",
        "💬 Ask Questions (RAG)"
    ])

    # TAB 1: Document Preview
    with tab1:
        st.subheader("Original vs Preprocessed Document Comparison")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Original Document**")
            st.image(original_display, use_container_width=True)
        with col2:
            st.markdown("**Preprocessed Document (Optimized for OCR)**")
            st.image(preprocessed_display, use_container_width=True)
            if apply_deskew and skew_angle != 0.0:
                st.info(f"Deskew Angle Detected and Corrected: **{skew_angle:.2f}°**")

    # TAB 2: OCR Results
    with tab2:
        st.subheader("OCR Raw Extraction Results")
        if st.session_state.ocr_results is not None:
            ocr_res = st.session_state.ocr_results
            
            # Confidence score visual
            conf = ocr_res["confidence"]
            st.markdown(f"#### Overall OCR Confidence Score: **{conf * 100:.2f}%**")
            st.progress(conf)
            
            col_img, col_txt = st.columns([1, 1])
            with col_img:
                st.markdown("**Bounding Boxes Overlay**")
                # Draw boxes on preprocessed color image
                # Ensure we have a BGR image to draw on
                vis_img_bgr = preprocessed_img.copy()
                if len(vis_img_bgr.shape) == 2:
                    vis_img_bgr = cv2.cvtColor(vis_img_bgr, cv2.COLOR_GRAY2BGR)
                vis_image = OCREngine.draw_bounding_boxes(vis_img_bgr, ocr_res["bounding_boxes"])
                vis_display = cv2.cvtColor(vis_image, cv2.COLOR_BGR2RGB)
                st.image(vis_display, use_container_width=True)
                
            with col_txt:
                st.markdown("**Extracted OCR Text**")
                st.text_area("Raw OCR Text Output", ocr_res["text"], height=500)
        else:
            st.info("Please click the **Analyze Document** button in the sidebar to run OCR.")

    # TAB 3: Corrected Text
    with tab3:
        st.subheader("OCR Error Correction Using Qwen LLM")
        if st.session_state.corrected_text is not None:
            col_ocr, col_corr = st.columns(2)
            with col_ocr:
                st.markdown("**Raw OCR Text**")
                st.text_area("Raw Text", st.session_state.ocr_results["text"], height=500, disabled=True, key="raw_ocr_read")
            with col_corr:
                st.markdown("**LLM Corrected Text**")
                st.text_area("Corrected Text", st.session_state.corrected_text, height=500, key="corr_ocr_read")
                
            # Dynamic Diff
            st.markdown("### Document Classification")
            doc_type = st.session_state.doc_type_info
            st.metric(
                label="Identified Document Category", 
                value=doc_type.get("document_type", "Other"), 
                delta=f"LLM Confidence: {doc_type.get('confidence', 0.0) * 100:.1f}%"
            )
        else:
            st.info("Please click the **Analyze Document** button in the sidebar to run LLM text correction.")

    # TAB 4: Structured JSON
    with tab4:
        st.subheader("Extracted Structured Information")
        if st.session_state.extracted_json is not None:
            extracted_data = st.session_state.extracted_json
            validation_data = st.session_state.validation_results or {}
            doc_type_data = st.session_state.doc_type_info or {}
            
            st.markdown("This JSON represents details extracted by the LLM from the corrected OCR text.")
            st.json(extracted_data)
            
            # Export buttons
            json_str = export_to_json(extracted_data, validation_data, doc_type_data)
            csv_str = export_to_csv(extracted_data, validation_data)
            
            col_dl1, col_dl2, _ = st.columns([1, 1, 2])
            with col_dl1:
                st.download_button(
                    label="📥 Download JSON Export",
                    data=json_str,
                    file_name=f"{os.path.splitext(uploaded_file.name)[0]}_results.json",
                    mime="application/json",
                    use_container_width=True
                )
            with col_dl2:
                st.download_button(
                    label="📥 Download CSV Export",
                    data=csv_str,
                    file_name=f"{os.path.splitext(uploaded_file.name)[0]}_results.csv",
                    mime="text/csv",
                    use_container_width=True
                )
        else:
            st.info("Please click the **Analyze Document** button in the sidebar to run entity extraction.")

    # TAB 5: Validation
    with tab5:
        st.subheader("Extracted Field Validation Results")
        if st.session_state.validation_results is not None:
            val_results = st.session_state.validation_results
            extracted_data = st.session_state.extracted_json
            
            st.markdown("Verification metrics check if LLM-extracted formatting matches official regex schemas.")
            
            # Construct tabular validation check
            table_rows = []
            
            fields_mapping = [
                ("email", "Email Address", "email_valid"),
                ("phone", "Phone Number (India)", "phone_valid"),
                ("pan_number", "PAN Card Number", "pan_valid"),
                ("aadhaar_number", "Aadhaar Card Number", "aadhaar_valid"),
                ("gst_number", "GSTIN Tax Code", "gst_valid"),
                ("date", "Document Date", "date_valid"),
                ("total_amount", "Total Monetary Value", "amount_valid")
            ]
            
            for key, name, val_key in fields_mapping:
                value = extracted_data.get(key)
                if value:
                    is_valid = val_results.get(val_key, False)
                    status_icon = "✅ Valid" if is_valid else "❌ Invalid format"
                    table_rows.append({
                        "Field": name,
                        "Extracted Value": str(value),
                        "Validation Status": status_icon
                    })
                    
            if table_rows:
                st.table(table_rows)
            else:
                st.info("None of the validation fields (Email, Phone, PAN, Aadhaar, GSTIN, Date, Amount) were extracted or found in the document.")
        else:
            st.info("Please click the **Analyze Document** button in the sidebar to view field validations.")

    # TAB 6: Ask Questions (RAG)
    with tab6:
        st.subheader("RAG Question-Answering Chat Interface")
        if st.session_state.corrected_text is not None:
            st.markdown("Ask questions about the uploaded document. The LLM will search the document and answer based on context snippets.")
            
            # QA instance loader
            llm_proc = get_llm_processor(model_id)
            qa_eng = get_qa_engine(llm_proc)
            
            # Form to ask question
            with st.form("qa_form", clear_on_submit=True):
                user_question = st.text_input("Ask a question about the document:")
                submit_question = st.form_submit_button("Send")
                
            if submit_question and user_question.strip():
                with st.spinner("Retrieving document snippets and generating answer..."):
                    answer = qa_eng.answer_question(user_question)
                    st.session_state.qa_chat_history.append((user_question, answer))
                    
            # Display chat history (reversed to show latest first)
            for idx, (q, a) in enumerate(reversed(st.session_state.qa_chat_history)):
                st.markdown(f"**Question:** {q}")
                st.markdown(f"**Answer:** {a}")
                st.markdown("---")
        else:
            st.info("Please click the **Analyze Document** button in the sidebar to enable Document QA.")

else:
    st.info("Please upload a document (Image or PDF) in the sidebar to get started.")
