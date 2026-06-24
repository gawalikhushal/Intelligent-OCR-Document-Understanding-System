import re
import logging
from dateutil.parser import parse as date_parse

logger = logging.getLogger(__name__)

class DataValidator:
    """
    Data validation module for verifying the formats of extracted structured information.
    """
    
    @staticmethod
    def validate_email(email: str) -> bool:
        """Validates standard email format."""
        if not email:
            return False
        pattern = r"^[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+$"
        return bool(re.match(pattern, email.strip()))

    @staticmethod
    def validate_phone(phone: str) -> bool:
        """Validates Indian phone number format (10 digits, optional country code prefix)."""
        if not phone:
            return False
        # Remove spaces, hyphens, and parentheses
        cleaned = re.sub(r"[\s\-\(\)]", "", phone.strip())
        pattern = r"^(?:\+91|91|0)?[6-9]\d{9}$"
        return bool(re.match(pattern, cleaned))

    @staticmethod
    def validate_pan(pan: str) -> bool:
        """Validates Indian Permanent Account Number (PAN) format: 5 letters, 4 digits, 1 letter."""
        if not pan:
            return False
        cleaned = pan.strip().upper()
        pattern = r"^[A-Z]{5}[0-9]{4}[A-Z]{1}$"
        return bool(re.match(pattern, cleaned))

    @staticmethod
    def validate_aadhaar(aadhaar: str) -> bool:
        """Validates 12-digit Aadhaar Card number (ignoring spaces or hyphens)."""
        if not aadhaar:
            return False
        # Remove spaces, hyphens
        cleaned = re.sub(r"[\s\-]", "", aadhaar.strip())
        pattern = r"^\d{12}$"
        return bool(re.match(pattern, cleaned))

    @staticmethod
    def validate_gstin(gst: str) -> bool:
        """Validates Indian GSTIN (Goods and Services Tax Identification Number) format (15 characters)."""
        if not gst:
            return False
        cleaned = gst.strip().upper()
        # 2 numbers (state code), 10 characters (PAN), 1 entity code, 1 default character 'Z', 1 checksum digit
        pattern = r"^\d{2}[A-Z]{5}\d{4}[A-Z]{1}[A-Z\d]{1}[Z]{1}[A-Z\d]{1}$"
        return bool(re.match(pattern, cleaned))

    @staticmethod
    def validate_date(date_str: str) -> bool:
        """Validates if the string can be parsed as a valid calendar date."""
        if not date_str:
            return False
        try:
            date_parse(date_str.strip())
            return True
        except Exception:
            return False

    @staticmethod
    def validate_amount(amount_str: str) -> tuple[bool, float | None]:
        """
        Validates if the amount is a valid numeric value.
        Extracts numbers and checks if they can be converted to float.
        """
        if not amount_str:
            return False, None
        
        # Match pattern like 12,345.50 or 500 or 12.50
        match = re.search(r"\d+(?:,\d{3})*(?:\.\d+)?", amount_str.strip())
        if not match:
            return False, None
            
        cleaned = match.group(0).replace(",", "")
        try:
            val = float(cleaned)
            return True, val
        except ValueError:
            return False, None

    def validate_all(self, extracted_data: dict) -> dict:
        """
        Validates all relevant fields in the extracted dictionary.
        
        Args:
            extracted_data (dict): Extracted structured data.
            
        Returns:
            dict: Validation results indicating validity of present fields.
        """
        results = {}
        
        # 1. Email
        email = extracted_data.get("email")
        if email:
            results["email_valid"] = self.validate_email(email)
            
        # 2. Phone
        phone = extracted_data.get("phone")
        if phone:
            results["phone_valid"] = self.validate_phone(phone)
            
        # 3. PAN
        pan = extracted_data.get("pan_number")
        if pan:
            results["pan_valid"] = self.validate_pan(pan)
            
        # 4. Aadhaar
        aadhaar = extracted_data.get("aadhaar_number")
        if aadhaar:
            results["aadhaar_valid"] = self.validate_aadhaar(aadhaar)
            
        # 5. GSTIN
        gst = extracted_data.get("gst_number")
        if gst:
            results["gst_valid"] = self.validate_gstin(gst)
            
        # 6. Date
        date_str = extracted_data.get("date")
        if date_str:
            results["date_valid"] = self.validate_date(date_str)
            
        # 7. Total Amount
        amount = extracted_data.get("total_amount")
        if amount:
            is_valid, parsed_val = self.validate_amount(amount)
            results["amount_valid"] = is_valid
            if is_valid:
                results["parsed_amount"] = parsed_val
                
        return results
