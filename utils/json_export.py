import json
import pandas as pd
import io
import logging

logger = logging.getLogger(__name__)

def export_to_json(extracted_data: dict, validation_results: dict, doc_type_info: dict) -> str:
    """
    Exports the document analysis results into a single formatted JSON string.
    """
    export_dict = {
        "metadata": doc_type_info,
        "extracted_data": extracted_data,
        "validation_results": validation_results
    }
    return json.dumps(export_dict, indent=2)

def export_to_csv(extracted_data: dict, validation_results: dict) -> str:
    """
    Exports the document analysis results into a CSV format string.
    Generates a tabular format showing: Field Name, Extracted Value, Validation Status.
    """
    rows = []
    
    # Core fields to include
    fields = [
        ("document_title", "Document Title", "N/A"),
        ("name", "Person Name", "N/A"),
        ("address", "Address", "N/A"),
        ("date", "Date", "date_valid"),
        ("phone", "Phone Number", "phone_valid"),
        ("email", "Email", "email_valid"),
        ("invoice_number", "Invoice Number", "N/A"),
        ("gst_number", "GST Number", "gst_valid"),
        ("pan_number", "PAN Number", "pan_valid"),
        ("aadhaar_number", "Aadhaar Number", "aadhaar_valid"),
        ("total_amount", "Total Amount", "amount_valid"),
        ("bank_details", "Bank Details", "N/A")
    ]
    
    for key, display_name, val_key in fields:
        value = extracted_data.get(key, "")
        
        # Determine validation status text
        if val_key == "N/A":
            status = "N/A"
        else:
            val_status = validation_results.get(val_key)
            if val_status is None:
                status = "Not Validated"
            elif val_status:
                status = "Valid"
            else:
                status = "Invalid"
                
        rows.append({
            "Field": display_name,
            "Value": str(value) if value is not None else "",
            "Validation Status": status
        })
        
    # Also handle 'other_important_fields'
    other_fields = extracted_data.get("other_important_fields", {})
    if isinstance(other_fields, dict):
        for key, value in other_fields.items():
            rows.append({
                "Field": f"Extra: {key}",
                "Value": str(value),
                "Validation Status": "N/A"
            })
            
    df = pd.DataFrame(rows)
    
    # Save to a string buffer and return
    csv_buffer = io.StringIO()
    df.to_csv(csv_buffer, index=False)
    return csv_buffer.getvalue()
