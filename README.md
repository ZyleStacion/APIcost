# APIcost

A research repository for evaluating LLM-based (DeepSeek V4) extraction techniques for legal and formal reports, with a specific focus on document layout analysis and cost estimation.

## 🚀 Overview

This project investigates the effectiveness and cost-efficiency of using models like `deepseek-v4-pro` to extract structured information from complex legal documents. It includes tools for processing raw text and full PDF reports, providing detailed metrics on token usage and estimated costs.

## 🛠️ Tech Stack

- **Language**: Python 3.x
- **APIs**: DeepSeek V4 (via OpenAI-compatible client)
- **Libraries**:
  - `openai`: For interacting with the DeepSeek API.
  - `pdfplumber`: For PDF text and block extraction.
  - `python-dotenv`: For managing environment variables.

## 📂 Project Structure

- `full_report_tokens.py`: The primary script for processing full PDF documents. It extracts layout blocks, sends them to DeepSeek for analysis, and generates a comprehensive cost and token usage report.
- `test_deepseek.py`: A lightweight testing script for verifying API connectivity and basic JSON extraction from text snippets.
- `test_pdf_layout.py`: Script for testing PDF layout extraction logic.
- `Review_of_the_Bail_Act_Report_Web.pdf`: Sample legal report used for analysis.
- `label.txt`: Configuration file containing labels for document layout analysis (e.g., Heading, Text, Table).
- `ResidentialTenancyDatabases_FinalReport.json`: Dataset of layout annotations used for reference or ground truth.

## ⚙️ Getting Started

### Prerequisites

Ensure you have Python 3.x installed. You can install the required dependencies using pip:

```bash
pip install openai pdfplumber python-dotenv
```

### Configuration

Create a `.env` file in the root directory and add your DeepSeek API key:

```env
DEEPSEEK_API_KEY=your_api_key_here
```

### Running the Analysis

#### Full PDF Analysis

To process the "Review of the Bail Act" report and generate a performance report:

```bash
python full_report_tokens.py
```

#### Basic API Test

To run a simple extraction test on a text snippet:

```bash
python test_deepseek.py
```

## 📊 Metrics & Cost Analysis

`full_report_tokens.py` provides detailed feedback on:
- **Prompt & Completion Tokens**: Tracking total usage.
- **Reasoning Tokens**: Specifically monitoring DeepSeek's reasoning output.
- **Cached Tokens**: Identifying savings from prompt caching.
- **Estimated Cost**: Calculated based on current DeepSeek pricing tiers ($0.14/1M input, $0.28/1M output).

## ⚖️ Development Conventions

- **JSON Output**: All extraction tasks should return structured JSON.
- **Batch Processing**: Large documents are processed in batches (default: 10 pages) to manage context limits and reliability.
- **Environment Safety**: Never hardcode API keys; always use `.env` files.
