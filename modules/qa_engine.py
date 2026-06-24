import numpy as np
import logging
from modules.llm_processor import LLMProcessor

logger = logging.getLogger(__name__)

# Try to import FAISS
FAISS_AVAILABLE = False
try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    logger.warning("FAISS-cpu is not installed. Falling back to NumPy-based cosine similarity search.")

class DocumentQAEngine:
    """
    RAG-based Question Answering Engine for documents using SentenceTransformers and local LLM.
    """
    def __init__(self, llm_processor: LLMProcessor, embedding_model_name: str = "all-MiniLM-L6-v2"):
        self.llm = llm_processor
        self.embedding_model_name = embedding_model_name
        self.embedder = None
        self.chunks = []
        self.embeddings = None
        self.faiss_index = None
        
        logger.info(f"Initializing QA Engine with embedding model: {embedding_model_name}")
        self._initialize_embedder()

    def _initialize_embedder(self):
        from sentence_transformers import SentenceTransformer
        # Load the sentence transformer model on CPU/GPU
        self.embedder = SentenceTransformer(self.embedding_model_name)
        logger.info("SentenceTransformer model successfully loaded.")

    def ingest_text(self, text: str):
        """
        Splits the text into chunks and builds the vector search index.
        """
        if not text.strip():
            self.chunks = []
            self.embeddings = None
            self.faiss_index = None
            return
            
        # 1. Chunking text
        self.chunks = self._split_text(text, chunk_size=400, chunk_overlap=80)
        logger.info(f"Split document into {len(self.chunks)} chunks.")
        
        if not self.chunks:
            return
            
        # 2. Embedding generation
        self.embeddings = self.embedder.encode(self.chunks, show_progress_bar=False)
        self.embeddings = np.array(self.embeddings).astype("float32")
        
        # 3. Index building
        if FAISS_AVAILABLE:
            try:
                d = self.embeddings.shape[1]
                # IndexFlatIP uses Inner Product (Cosine similarity when normalized)
                self.faiss_index = faiss.IndexFlatIP(d)
                
                # Normalize embeddings for cosine similarity
                norm_embs = self.embeddings / np.linalg.norm(self.embeddings, axis=1, keepdims=True)
                self.faiss_index.add(norm_embs)
                logger.info("FAISS search index created successfully.")
            except Exception as e:
                logger.error(f"FAISS index construction failed: {str(e)}. Falling back to NumPy.")
                self.faiss_index = None
        else:
            logger.info("Using NumPy-based matrix multiplication for cosine similarity search.")

    def retrieve_context(self, query: str, k: int = 3) -> list[str]:
        """
        Retrieves the top K most relevant text chunks for the query.
        """
        if not self.chunks or self.embeddings is None:
            return []
            
        k = min(k, len(self.chunks))
        if k == 0:
            return []
            
        query_emb = self.embedder.encode([query], show_progress_bar=False)[0].astype("float32")
        
        if FAISS_AVAILABLE and self.faiss_index is not None:
            try:
                # Normalize query embedding
                query_emb_norm = query_emb / np.linalg.norm(query_emb)
                query_emb_norm = np.expand_dims(query_emb_norm, axis=0)
                
                # Search
                _, indices = self.faiss_index.search(query_emb_norm, k)
                retrieved = [self.chunks[idx] for idx in indices[0] if idx != -1]
                return retrieved
            except Exception as e:
                logger.error(f"FAISS search failed: {str(e)}. Falling back to NumPy.")
                
        # NumPy-based Cosine Similarity fallback
        try:
            # Normalize embeddings and query
            norm_embs = self.embeddings / np.linalg.norm(self.embeddings, axis=1, keepdims=True)
            norm_query = query_emb / np.linalg.norm(query_emb)
            
            # Compute inner products
            similarities = np.dot(norm_embs, norm_query)
            
            # Get top K indices
            top_k_indices = np.argsort(similarities)[-k:][::-1]
            retrieved = [self.chunks[idx] for idx in top_k_indices]
            return retrieved
        except Exception as e:
            logger.error(f"NumPy vector search failed: {str(e)}")
            return []

    def answer_question(self, query: str) -> str:
        """
        Retrieves relevant chunks and generates an answer using the LLM.
        """
        if not self.chunks:
            return "No document text loaded. Please upload a document first."
            
        # Retrieve context
        context_chunks = self.retrieve_context(query, k=3)
        context_text = "\n---\n".join(context_chunks)
        
        system_prompt = (
            "You are an AI assistant answering questions about an uploaded document.\n"
            "Use ONLY the provided document snippets to answer the user's question. "
            "Your answer must be accurate, factual, and based solely on the text provided. "
            "If the text does not contain the answer, say 'I cannot find the answer in the document.'\n"
            "Do not make up facts. Keep the answer concise and direct."
        )
        
        user_prompt = (
            f"Document Snippets:\n{context_text}\n\n"
            f"Question: {query}\n\n"
            "Answer:"
        )
        
        answer = self.llm.run_prompt(system_prompt, user_prompt)
        return answer

    def _split_text(self, text: str, chunk_size: int = 400, chunk_overlap: int = 80) -> list[str]:
        """Splits text into words and groups them into chunks with overlap."""
        words = text.split()
        if not words:
            return []
            
        chunks = []
        current_chunk = []
        current_len = 0
        
        # Estimate words to overlap based on average word length of 6 characters
        overlap_words_count = max(1, int(chunk_overlap / 6))
        
        i = 0
        while i < len(words):
            word = words[i]
            current_chunk.append(word)
            current_len += len(word) + 1  # count word + space
            
            if current_len >= chunk_size:
                chunks.append(" ".join(current_chunk))
                # Slide back for overlap
                i = max(i - overlap_words_count + 1, i)
                current_chunk = []
                current_len = 0
            
            i += 1
            
        if current_chunk:
            chunks.append(" ".join(current_chunk))
            
        return chunks
