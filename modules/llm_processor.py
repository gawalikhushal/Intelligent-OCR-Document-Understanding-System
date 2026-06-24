import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
import logging
import json
import re

logger = logging.getLogger(__name__)

class LLMProcessor:
    """
    Hugging Face LLM Processor using Qwen2.5-Instruct models for OCR text correction
    and structured information extraction.
    """
    def __init__(self, model_id: str = "Qwen/Qwen2.5-0.5B-Instruct"):
        self.model_id = model_id
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Loading LLM model {model_id} on {self.device}...")
        
        # Load Tokenizer and Model
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        
        # Load model with memory-efficient datatypes if CPU
        if self.device == "cpu":
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id, 
                torch_dtype=torch.float32,
                device_map="cpu"
            )
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id,
                torch_dtype=torch.float16,
                device_map="auto"
            )
            
        self.pipe = pipeline(
            "text-generation", 
            model=self.model, 
            tokenizer=self.tokenizer,
            max_new_tokens=512,
            temperature=0.1,
            do_sample=False
        )
        logger.info("LLM model successfully loaded.")

    def run_prompt(self, system_prompt: str, user_prompt: str) -> str:
        """Helper to run a conversation template in Qwen."""
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        # Format using model chat template
        prompt = self.tokenizer.apply_chat_template(
            messages, 
            tokenize=False, 
            add_generation_prompt=True
        )
        
        # Run generation
        outputs = self.pipe(prompt)
        response = outputs[0]["generated_text"]
        
        # Extract the assistant's turn
        # apply_chat_template outputs assistant text at the end
        # We can extract it by taking the substring after the last prompt token
        # For Qwen, `<|im_start|>assistant` is the assistant marker
        assistant_marker = "<|im_start|>assistant\n"
        if assistant_marker in response:
            parts = response.split(assistant_marker)
            response = parts[-1].strip()
            # Clean up potential trailing end marker
            response = response.replace("<|im_end|>", "").strip()
            
        return response

    def correct_ocr_text(self, ocr_text: str) -> str:
        """
        Corrects OCR spelling, layout, and scanning mistakes.
        """
        if not ocr_text.strip():
            return ""
            
        system_prompt = (
            "You are an OCR correction expert.\n"
            "Correct spelling, layout, and scanner-introduced errors in the provided text.\n"
            "CRITICAL: Do not change any factual details, numbers, dates, emails, or names.\n"
            "Do not add any greetings, preambles, explanations, or markdown code blocks. "
            "Just return the corrected text itself."
        )
        
        user_prompt = f"OCR Text:\n{ocr_text}\n\nCorrected Text:"
        
        corrected = self.run_prompt(system_prompt, user_prompt)
        return corrected

    def extract_structured_data(self, text: str) -> dict:
        """
        Extracts entities and document details from the text in structured JSON format.
        """
        if not text.strip():
            return {}
            
        system_prompt = (
            "You are a structured data extractor.\n"
            "Analyze the text and extract details into the specified JSON format.\n"
            "Ensure the output is ONLY a valid JSON block matching the schema below. "
            "Do not include any intro, explanation, or markdown formatting tags.\n\n"
            "JSON Schema:\n"
            "{\n"
            '  "document_title": "string or null",\n'
            '  "name": "string or null",\n'
            '  "address": "string or null",\n'
            '  "date": "string or null",\n'
            '  "phone": "string or null",\n'
            '  "email": "string or null",\n'
            '  "invoice_number": "string or null",\n'
            '  "gst_number": "string or null",\n'
            '  "pan_number": "string or null",\n'
            '  "aadhaar_number": "string or null",\n'
            '  "total_amount": "string or null",\n'
            '  "bank_details": "string or null",\n'
            '  "other_important_fields": {}\n'
            "}"
        )
        
        user_prompt = f"Document Text:\n{text}\n\nExtracted JSON:"
        
        raw_output = self.run_prompt(system_prompt, user_prompt)
        
        # Clean JSON if model output includes markdown backticks (e.g. ```json ... ```)
        cleaned_json = raw_output
        if "```json" in cleaned_json:
            cleaned_json = cleaned_json.split("```json")[-1].split("```")[0].strip()
        elif "```" in cleaned_json:
            cleaned_json = cleaned_json.split("```")[-1].split("```")[0].strip()
            
        try:
            parsed = json.loads(cleaned_json)
            return parsed
        except json.JSONDecodeError:
            # Fallback regex extraction if model didn't output clean JSON
            logger.warning("Failed to decode model JSON output. Trying regex extraction...")
            try:
                json_match = re.search(r"\{.*\}", cleaned_json, re.DOTALL)
                if json_match:
                    return json.loads(json_match.group(0))
            except Exception as e:
                logger.error(f"Regex JSON recovery failed: {str(e)}")
            
            return {
                "document_title": None,
                "name": None,
                "address": None,
                "date": None,
                "phone": None,
                "email": None,
                "invoice_number": None,
                "gst_number": None,
                "pan_number": None,
                "aadhaar_number": None,
                "total_amount": None,
                "bank_details": None,
                "other_important_fields": {},
                "parsing_error": "Model response could not be parsed as JSON.",
                "raw_response": raw_output
            }
