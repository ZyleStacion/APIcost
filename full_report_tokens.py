import pdfplumber
from openai import OpenAI
import json
import os
import time
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# --- CONFIGURATION ---
PDF_PATH = "Review_of_the_Bail_Act_Report_Web.pdf"
LABEL_FILE = "label.txt"
OUTPUT_FILE = "BailAct_DeepseekOutput.json"
MODEL = "deepseek-v4-pro"
BATCH_SIZE = 10  # Process in chunks of 10 pages to manage context and reliability
API_KEY = os.getenv("DEEPSEEK_API_KEY")

client = OpenAI(
    api_key=API_KEY,
    base_url="https://api.deepseek.com"
)

def extract_pdf_data(doc, start_page, end_page):
    extracted_data = []
    for page_num in range(start_page, end_page):
        page = doc.pages[page_num]
        words = page.extract_words()
        page_content = []
        for w in words:
            page_content.append({
                "bbox": [round(w.get('x0', 0), 2), round(w.get('top', 0), 2), round(w.get('x1', 0), 2), round(w.get('bottom', 0), 2)],
                "text": w.get('text', '').strip()
            })
        extracted_data.append({
            "page": page_num + 1,
            "blocks": page_content
        })
    return extracted_data

def get_labels(label_file):
    import re
    with open(label_file, "r") as f:
        content = f.read()
    labels = re.findall(r'<Label value="([^"]+)"', content)
    return labels

def main():
    if not API_KEY:
        print("Error: DEEPSEEK_API_KEY not found in environment.")
        return

    doc = pdfplumber.open(PDF_PATH)
    total_pages = len(doc.pages)
    labels = get_labels(LABEL_FILE)
    all_results = []


    print(f"--- Processing Full Document: {PDF_PATH} ({total_pages} pages) ---")
    
    for i in range(0, total_pages, BATCH_SIZE):
        start_time = time.time()
        end_page = min(i + BATCH_SIZE, total_pages)
        print(f"Processing Batch: Pages {i+1} to {end_page}...", end="", flush=True)

        pdf_data = extract_pdf_data(doc, i, end_page)
        
        prompt = f"""
        
        Identify the layout of these PDF pages using: {', '.join(labels)}
        Return a JSON array of pages, each containing bounding box coordinates, along with their assigned label.
        Ensure each element of the array follows this format:
            {{
                "x":  <X-coordinate>,
                "y":  <Y-coordinate>,
                "width":  <Width>,
                "height":  <Height>,
                "rotation":  <Rotation>,
                "rectanglelabels":  [
                                        "<Label>"
                                    ]
            }}"
        
        PDF DATA:
        {json.dumps(pdf_data)}
        
        """ 

        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": "You are a specialized document layout analyzer. Return JSON only."},
                    {"role": "user", "content": prompt}
                ],
                response_format={"type": "json_object"}
            )
            
            # Save the responses to a the OUTPUT_FILE
            raw_content = response.choices[0].message.content or "{}"
            parsed = json.loads(raw_content)

            if isinstance(parsed, dict) and "pages" in parsed and isinstance(parsed["pages"], list):
                batch_pages = parsed["pages"]
            elif isinstance(parsed, list):
                batch_pages = parsed
            else:
                batch_pages = [parsed]

            all_results.extend(batch_pages)
            elapsed = time.time() - start_time

            print(f" Done ({elapsed:.2f}s)")
            
        except Exception as e:
            print(f" Error in batch {i//BATCH_SIZE + 1}: {e}")

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)

    print(f"Saved {len(all_results)} items to {OUTPUT_FILE}")
if __name__ == "__main__":
    main()
