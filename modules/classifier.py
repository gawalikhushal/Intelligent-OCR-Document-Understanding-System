import logging
import json
import re
from modules.llm_processor import LLMProcessor

logger = logging.getLogger(__name__)

class DocumentClassifier:
    """
    Document classification module utilizing the LLM to identify the category of a document.
    """
    def __init__(self, llm_processor: LLMProcessor):
        self.llm = llm_processor
        self.categories = [
            "Invoice",
            "Receipt",
            "Resume",
            "Aadhaar Card",
            "PAN Card",
            "Driving License",
            "Passport",
            "Bank Statement",
            "Other"
        ]

    def classify_document(self, text: str) -> dict:
        """
        Classifies the document text into one of the predefined categories.
        
        Args:
            text (str): Corrected document text.
            
        Returns:
            dict: {"document_type": "...", "confidence": 0.93}
        """
        if not text.strip():
            return {"document_type": "Other", "confidence": 0.0}
            
        system_prompt = (
            "You are a document classification expert.\n"
            f"Classify the input text into exactly one of the following categories: {', '.join(self.categories)}.\n"
            "Return ONLY a valid JSON object matching the schema below. "
            "Do not add any preamble, explanations, or markdown code blocks.\n\n"
            "Schema:\n"
            "{\n"
            '  "document_type": "string",\n'
            '  "confidence": float\n'
            "}"
        )
        
        user_prompt = (
            f"Document Text:\n{text[:2000]}\n\n" # Limit text to save token processing
            "Classified JSON:"
        )
        
        raw_output = self.llm.run_prompt(system_prompt, user_prompt)
        
        # Clean JSON if model output includes markdown backticks
        cleaned_json = raw_output
        if "```json" in cleaned_json:
            cleaned_json = cleaned_json.split("```json")[-1].split("```")[0].strip()
        elif "```" in cleaned_json:
            cleaned_json = cleaned_json.split("```")[-1].split("```")[0].strip()
            
        try:
            parsed = json.loads(cleaned_json)
            # Ensure the document_type is one of our categories
            doc_type = parsed.get("document_type", "Other")
            if doc_type not in self.categories:
                # Find best matching category
                matched = False
                for cat in self.categories:
                    if cat.lower() in doc_type.lower():
                        parsed["document_type"] = cat
                        matched = True
                        break
                if not matched:
                    parsed["document_type"] = "Other"
            
            parsed["confidence"] = float(parsed.get("confidence", 0.70))
            return parsed
            
        except (json.JSONDecodeError, ValueError, KeyError) as e:
            logger.warning(f"Failed to parse document classification response: {raw_output}. Error: {str(e)}")
            
            # Simple regex search as backup
            doc_type = "Other"
            for cat in self.categories:
                if re.search(r'\b' + re.escape(cat) + r'\b', raw_output, re.IGNORECASE):
                    doc_type = cat
                    break
                    
            return {
                "document_type": doc_type,
                "confidence": 0.50
            }
