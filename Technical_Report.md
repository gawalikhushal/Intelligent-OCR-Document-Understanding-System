# Engineering Technical Report: Intelligent OCR System

**Author**: Senior AI/ML & Systems Engineer  
**Project**: Open-Source Intelligent Document Processing Dashboard  

---

## 1. System Architecture & Workflow

The Intelligent OCR System is designed as a modular, pipe-and-filter pipeline to ingest unstructured documents and generate validated, queryable structured data.

```text
  [ PDF / Image Input ]
           │
           ▼
  [ PyMuPDF Converter ]  ── (converts PDF pages to images)
           │
           ▼
  [ OpenCV Preprocessor ] ── (Grayscale, Blur, Deskew, CLAHE, Adaptive Threshold)
           │
           ▼
     [ OCR Engine ]      ── (PaddleOCR / EasyOCR / TrOCR Bounding Box & Text)
           │
           ▼
  [ Qwen LLM Correct ]   ── (Corrects OCR spelling/layout anomalies)
           │
           ├──► [ Document Classification ] ──► (Zero-shot classification JSON)
           ├──► [ Structured Extraction ]   ──► (Entity extraction JSON)
           │                                          │
           │                                          ▼
           │                                   [ Data Validator ] ──► (Regex + format checks)
           ▼
  [ Embeddings & RAG ]   ── (SentenceTransformers + NumPy / FAISS vector search Q&A)
```

### 1.1 Document Ingestion & Page Conversion
For multi-page PDF ingestion, standard libraries like `pdf2image` require a system-level installation of `poppler` binaries, which complicates deployment. To maintain a production-ready, self-contained Python stack, we selected **PyMuPDF (`fitz`)**. PyMuPDF is a fast C-based rendering library that parses and renders PDF pages to RGB numpy arrays directly inside Python without external binaries.

### 1.2 OpenCV Image Preprocessing
OCR quality is heavily dependent on text line clarity, high contrast, and character alignment. The preprocessing module uses:
- **Skew Correction**: Uses Hough Line Transform to detect text line angles, computes the median tilt, and applies affine warp rotation using a bilinear interpolation mode (`cv2.INTER_CUBIC`) with a white background padding.
- **Grayscale Conversion**: Eliminates color channels and reduces processing complexity.
- **CLAHE (Contrast Limited Adaptive Histogram Equalization)**: Equalizes image contrast locally rather than globally, which prevents clipping and noise amplification in unevenly illuminated scans.
- **Adaptive Thresholding**: Converts images to binary (B&W) by calculating localized Gaussian-weighted threshold values, extracting text from complex backgrounds.
- **Noise Filters**: Gaussian Blur and Median Blur smooth speckles and pixel-level scan artifacts.

---

## 2. OCR Text & Layout Extraction

To support varied environments, we implemented a unified **OCREngine** that wraps three open-source frameworks:

1. **PaddleOCR**: A deep learning OCR from Baidu, optimized for speed and high detection accuracy, especially for multilingual and tabular layouts.
2. **EasyOCR**: A PyTorch-based OCR engine using a ResNet-CRAFT text detector and a BiLSTM-CTC text recognizer. It performs exceptionally well on standard documents.
3. **TrOCR (Transformer OCR)**: A pure PyTorch model from Microsoft that uses a vision-encoder (ViT) and text-decoder (RoBERTa).
   - *Line Segmentation Logic*: Since TrOCR is designed for single-line recognition, we implemented a classical computer vision pipeline in OpenCV: we binarize the image, apply a horizontal morphological dilation (`cv2.dilate` with a horizontal rectangular kernel) to merge letters and words into continuous line contours, extract bounding boxes, and sort them top-to-bottom. Each line block is then fed to the TrOCR model. This hybrid approach is lightweight and avoids the latency of deep text detectors.

---

## 3. Large Language Model Integration

### 3.1 Model Choice and Hardware Constraints
Running large language models locally on typical user hardware presents a memory constraint. Since the user system is a **CPU-only Windows machine with 8 GB of RAM** and very little free memory (~500 MB), loading a 7B parameter model (which requires ~14 GB of RAM at 16-bit precision, or ~5-6 GB at 4-bit quantization) is unfeasible.
- **Selected Model**: **`Qwen/Qwen2.5-0.5B-Instruct`** and **`Qwen/Qwen2.5-1.5B-Instruct`**.
- **Rationale**: Qwen2.5 is a state-of-the-art multilingual model family showing outstanding performance in instruction following, JSON formatting, and entity extraction. The 0.5B parameters model occupies only ~950 MB of RAM, and the 1.5B model occupies ~3 GB, allowing them to load and run on CPU environments without memory thrashing.

### 3.2 Prompt Engineering & Structured Outputs
To enforce deterministic outputs, we wrote instruction templates that strip out LLM filler words, greetings, and markdown wrapping. We leverage Qwen’s chat template structures using `apply_chat_template` to separate instructions (System Role) from the data (User Role).
- **Correction Prompt**: Instructs the LLM to act as an OCR corrector, correcting spelling mistakes while keeping numbers, names, and factual content unmodified.
- **Extraction Prompt**: Feeds the corrected text to the LLM and demands an output conforming strictly to a target JSON schema. It supports extracting typical document fields (Invoice Numbers, GSTINs, bank accounts, dates, etc.) and captures arbitrary extra fields under `other_important_fields`.

---

## 4. Data Validation and Semantic RAG

### 4.1 Schema-Based Format Validation
The extraction pipeline validates fields using regular expressions (regex) matching standard national formats:
- **Email**: Standard RFC 5322 regex.
- **Phone**: Indian phone numbers matching standard formats (10 digits, optional country code `+91` or `91`).
- **PAN Card**: Format `[A-Z]{5}[0-9]{4}[A-Z]{1}`.
- **Aadhaar Card**: 12 digits, stripping spaces and hyphens.
- **GSTIN**: 15-character Goods & Services Tax ID validation conforming to standard state-code, PAN, entity, Z-default, and checksum structure.
- **Dates**: Uses `dateutil.parser` to parse dates of arbitrary string formats.
- **Monetary Value**: Strip currencies and parse to floats for logical check.

### 4.2 Local RAG (Retrieval-Augmented Generation) QA Engine
To answer questions about the document:
1. **Text Chunking**: The corrected text is divided into overlapping blocks (400 words with 80-word overlap) to preserve sentential context.
2. **Embeddings**: We use the Hugging Face `sentence-transformers/all-MiniLM-L6-v2` model (~80 MB) to encode chunks into 384-dimensional dense vector spaces.
3. **Dual Vector Store (FAISS + NumPy)**:
   - Due to potential issues building/installing native C++ wheels for `faiss-cpu` on Windows with newer Python versions, we developed a **NumPy-based Cosine Similarity Vector Store** as a fallback. It normalizes text embeddings and computes cosine similarity via dot product:
     $$\text{Cosine Similarity} = \frac{\mathbf{A} \cdot \mathbf{B}}{\|\mathbf{A}\| \|\mathbf{B}\|}$$
   - This fallback is fully self-contained, requires no compilation, and retrieves chunks in sub-millisecond speeds.
4. **Contextual LLM Generation**: The retrieved text chunks are formatted as a prompt context to Qwen, which is instructed to answer the user query based *only* on the retrieved text, outputting "I cannot find the answer" if the context does not contain the answer.

---

## 5. Engineering Challenges and Solutions

### 5.1 RAM Optimization
**Challenge**: Streamlit's reactive execution model re-evaluates the entire script on every user interaction (e.g. typing a question). Loading OCR and LLM models on every rerun would take minutes and exhaust system memory.
**Solution**: We wrapped model loading functions in Streamlit's `@st.cache_resource` caching decorator, ensuring the models are initialized once and stored in memory. We stored the extracted text, JSON, and document metadata inside `st.session_state` to prevent recalculation.

### 5.2 Python 3.13 Wheels and Binaries
**Challenge**: Python 3.13 is very new. Pre-compiled wheels for key libraries (like PaddlePaddle for PaddleOCR, or FAISS-cpu) may fail to install on Windows.
**Solution**:
1. Designed a runtime check that dynamically imports `paddleocr` and `easyocr`. If an import fails, the UI disables that option and suggests the pure-python TrOCR pipeline.
2. Developed the NumPy-based vector store which guarantees RAG functionality even if `faiss-cpu` is not compiled.

### 5.3 Deterministic JSON Parsing
**Challenge**: Language models occasionally output markdown tags (e.g., ` ```json ... ``` `) or introductory sentences, which break standard `json.loads`.
**Solution**: We implemented regex cleansing to strip backticks and isolate the JSON block `{...}` before parsing. If parsing still fails, the system executes a regex recovery parser.
