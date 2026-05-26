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
    
    total_metrics = {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "reasoning_tokens": 0,
        "cached_tokens": 0,
        "total_cost": 0.0,
        "total_time": 0.0,
        "batches_processed": 0
    }

    # DeepSeek Pricing (V4 estimated/current rates)
    INPUT_RATE = 0.14 / 1_000_000  # $0.14 per 1M tokens
    OUTPUT_RATE = 0.28 / 1_000_000 # $0.28 per 1M tokens

    print(f"--- Processing Full Document: {PDF_PATH} ({total_pages} pages) ---")
    
    for i in range(0, total_pages, BATCH_SIZE):
        start_time = time.time()
        end_page = min(i + BATCH_SIZE, total_pages)
        print(f"Processing Batch: Pages {i+1} to {end_page}...", end="", flush=True)
        
        pdf_data = extract_pdf_data(doc, i, end_page)
        
        prompt = f"""
You are an expert document layout analysis system.
Identify the layout of these PDF pages using: {', '.join(labels)}
Return a JSON array of pages, each containing blocks with their assigned label.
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
            
            elapsed = time.time() - start_time
            usage = response.usage
            
            # Update metrics
            total_metrics["prompt_tokens"] += usage.prompt_tokens
            total_metrics["completion_tokens"] += usage.completion_tokens
            total_metrics["reasoning_tokens"] += getattr(usage.completion_tokens_details, 'reasoning_tokens', 0)
            total_metrics["cached_tokens"] += getattr(usage.prompt_tokens_details, 'cached_tokens', 0)
            
            batch_cost = (usage.prompt_tokens * INPUT_RATE) + (usage.completion_tokens * OUTPUT_RATE)
            total_metrics["total_cost"] += batch_cost
            total_metrics["total_time"] += elapsed
            total_metrics["batches_processed"] += 1
            
            print(f" Done ({elapsed:.2f}s, Cost: ${batch_cost:.4f})")
            
        except Exception as e:
            print(f" Error in batch {i//BATCH_SIZE + 1}: {e}")

    # Generate Report
    print("\n" + "="*40)
    print("      COMPREHENSIVE METRICS REPORT")
    print("="*40)
    print(f"Document:            {PDF_PATH}")
    print(f"Total Pages:         {total_pages}")
    print(f"Batches Processed:   {total_metrics['batches_processed']}")
    print(f"Total Time:          {total_metrics['total_time']:.2f} seconds")
    print(f"Avg Time per Page:   {total_metrics['total_time']/total_pages:.2f} seconds")
    print("-" * 40)
    print(f"Prompt Tokens:       {total_metrics['prompt_tokens']:,}")
    print(f"Completion Tokens:   {total_metrics['completion_tokens']:,}")
    print(f"Reasoning Tokens:    {total_metrics['reasoning_tokens']:,}")
    print(f"Cached Tokens:       {total_metrics['cached_tokens']:,}")
    print("-" * 40)
    print(f"TOTAL ESTIMATED COST: ${total_metrics['total_cost']:.4f}")
    print(f"Avg Cost per Page:    ${total_metrics['total_cost']/total_pages:.6f}")
    print("="*40)

if __name__ == "__main__":
    main()
