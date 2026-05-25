import fitz  # PyMuPDF
from openai import OpenAI
import json
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# --- CONFIGURATION ---
PDF_PATH = "Review_of_the_Bail_Act_Report_Web.pdf"
LABEL_FILE = "label.txt"
MODEL = "deepseek-v4-pro"
PAGES_TO_TEST = 10
API_KEY = os.getenv("DEEPSEEK_API_KEY")

client = OpenAI(
    api_key=API_KEY,
    base_url="https://api.deepseek.com"
)

def extract_pdf_data(path, num_pages):
    doc = fitz.open(path)
    extracted_data = []
    
    for page_num in range(min(num_pages, len(doc))):
        page = doc[page_num]
        # Get blocks of text with their coordinates and content
        blocks = page.get_text("blocks")
        page_content = []
        for b in blocks:
            # b = (x0, y0, x1, y1, "text", block_no, block_type)
            page_content.append({
                "bbox": [round(b[0], 2), round(b[1], 2), round(b[2], 2), round(b[3], 2)],
                "text": b[4].strip()
            })
        extracted_data.append({
            "page": page_num + 1,
            "blocks": page_content
        })
    return extracted_data

def get_labels(label_file):
    # Simple extraction of labels from the XML-like label.txt
    import re
    with open(label_file, "r") as f:
        content = f.read()
    labels = re.findall(r'<Label value="([^"]+)"', content)
    return labels

def main():
    if not API_KEY:
        print("Error: DEEPSEEK_API_KEY not found in environment.")
        return

    print(f"--- Extracting first {PAGES_TO_TEST} pages from {PDF_PATH} ---")
    pdf_data = extract_pdf_data(PDF_PATH, PAGES_TO_TEST)
    labels = get_labels(LABEL_FILE)
    
    prompt = f"""
You are an expert document layout analysis system.
Your task is to identify the layout of the provided PDF pages using the following labels:
{', '.join(labels)}

For each block of text provided, assign the most appropriate label from the list.
The blocks include bounding box coordinates [x0, y0, x1, y1] and the text content.

Return the result as a JSON array of pages, where each page contains an array of identified blocks with their label.

PDF DATA (First {PAGES_TO_TEST} pages):
{json.dumps(pdf_data, indent=2)}
"""

    print(f"--- Sending request to {MODEL} ---")
    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": "You are a specialized document layout analyzer."},
                {"role": "user", "content": prompt}
            ],
            response_format={"type": "json_object"}
        )

        print("\n--- ANALYSIS COMPLETE ---")
        
        print("\n--- TOKEN USAGE & COST ---")
        usage = response.usage
        print(usage)
        
        input_cost = (usage.prompt_tokens / 1_000_000) * 0.14
        output_cost = (usage.completion_tokens / 1_000_000) * 0.28
        total_cost = input_cost + output_cost
        
        print(f"Estimated Cost (USD): ${total_cost:.6f}")
        
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()
