# Intelligent OCR System Using Open-Source LLMs

A production-ready Intelligent OCR (Optical Character Recognition) and document understanding dashboard built using Python, Streamlit, OpenCV, EasyOCR/TrOCR, and Qwen2.5-Instruct Large Language Models.

This application accepts document images (JPG, JPEG, PNG) and multi-page PDF files, preprocesses them using OpenCV filters to enhance text quality, extracts text via local OCR engines, corrects OCR scanning errors using an LLM, structures the data into a schema-conforming JSON, classifies the document type, validates regulatory fields (Email, Phone, GSTIN, PAN, Aadhaar, Dates, Amounts), and allows interactive context-aware QA (RAG) using a Sentence-Transformers vector search.

---

## Architecture Overview

```mermaid
graph TD
    A[Upload File: PDF / Image] --> B{File Type}
    B -->|PDF| C[PyMuPDF Page Converter]
    B -->|Image| D[Load Image]
    C --> E[OpenCV Preprocessing Pipeline]
    D --> E
    E --> F[OCR Engine Selector]
    F -->|EasyOCR / TrOCR / PaddleOCR| G[Text & Bounding Box Extraction]
    G --> H[LLM Text Correction]
    H --> I[LLM Information Extraction & JSON Structuring]
    H --> J[LLM Zero-Shot Document Classification]
    I --> K[Regex & Type Validation]
    H --> L[Sentence-Transformers Embedding + Vector Search]
    L --> M[RAG Q&A Engine]
    
    subgraph UI Tabs
        N[Document Preview]
        O[OCR Extraction]
        P[Corrected Text]
        Q[Structured JSON & Export]
        R[Data Validation]
        S[Ask Questions Chat]
    end
    
    E -.-> N
    G -.-> O
    H -.-> P
    I -.-> Q
    K -.-> R
    M -.-> S
```

---

## Project Structure

```text
intelligent_ocr/
├── app.py                   # Streamlit Frontend Dashboard Application
├── requirements.txt         # Package Dependencies
├── README.md                # General Information & Installation Guide
├── Technical_Report.md      # Systems Design & Engineering Report
├── Dockerfile               # Docker Container configuration
├── verify_system.py         # Testing/Verification Script
│
├── modules/
│   ├── preprocess.py        # OpenCV Preprocessing Module
│   ├── ocr_engine.py        # Unified OCR Wrapper (PaddleOCR, EasyOCR, TrOCR)
│   ├── llm_processor.py     # Local LLM Processor (Qwen2.5-Instruct Loader)
│   ├── classifier.py        # LLM-based zero-shot document classifier
│   ├── validator.py         # Formatting validator (Aadhaar, PAN, GSTIN, etc.)
│   └── qa_engine.py         # RAG Question Answering (FAISS + Cosine Similarity)
│
└── utils/
    ├── pdf_converter.py     # PDF to PIL converter
    └── json_export.py       # Exporter helper for JSON and CSV structures
```

---

## Installation & Setup

### Prerequisites
- Python 3.10 - 3.13
- Git

### 1. Clone or Open Workspace
Navigate to the directory in your shell:
```bash
cd intelligent_ocr
```

### 2. Create and Activate Virtual Environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install --upgrade pip
# Install CPU-specific PyTorch (speeds up install and uses less disk space on CPU environments)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
# Install remaining dependencies
pip install -r requirements.txt
```

*Note: The system automatically uses cpu devices for PyTorch. If you have an NVIDIA GPU, you can install the standard torch package (`pip install torch torchvision`) for faster hardware execution.*

---

## Running the Application

### 1. Verify Core Code Functionality
Run the custom testing script to check dependencies, image processing algorithms, regex rules, and word chunking:
```bash
python verify_system.py
```

### 2. Run the Streamlit Dashboard
```bash
streamlit run app.py
```
This command will spin up a server. Open your web browser and navigate to the local URL (usually `http://localhost:8501`).

### 3. Usage Steps
1. **Upload a Document** (or drag & drop a PDF or PNG/JPG image) in the sidebar.
2. If it is a PDF with multiple pages, use the page selector dropdown.
3. Configure **OpenCV Preprocessing** sliders in the sidebar (you will see the image update immediately in the **Document Preview** tab).
4. Select the desired **OCR Engine** (EasyOCR, TrOCR, or PaddleOCR) and the **LLM Model Size** (0.5B parameters is recommended for low-memory CPU environments).
5. Click **🚀 Analyze Document** to execute OCR and LLM stages.
6. Explore results inside the tabs, download CSV or JSON files, and ask question queries in the Chat tab!

---

## Docker Deployment

You can containerize the application to make it environment-independent.

### 1. Build the Docker Image
```bash
docker build -t intelligent-ocr-system .
```

### 2. Run the Container
```bash
docker run -p 8501:8501 intelligent-ocr-system
```
Access the dashboard at `http://localhost:8501`.
