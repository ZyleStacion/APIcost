# APIcost Workspace Guide

This workspace is dedicated to researching and testing LLM-based extraction techniques for legal and formal reports, with a specific focus on cost analysis and document layout.

## 🚀 Project Overview

The primary goal is to evaluate the effectiveness and cost of using models like DeepSeek V4 for extracting structured data from legal documents. The project also utilizes document layout annotations to understand the structural context of the reports.

### Tech Stack

- **Language**: Python
- **APIs**: DeepSeek V4 (via OpenAI-compatible client)
- **Data Formats**: JSON (for annotations and extraction results)

## 📂 Key Files

- **`test_deepseek.py`**: The main testing script. It sends a sample legal text to the DeepSeek API (`deepseek-v4-pro`) and requests a structured JSON extraction (title, hierarchy, metadata, etc.). It also logs token usage for cost estimation.
- **`ResidentialTenancyDatabases_FinalReport.json`**: A comprehensive dataset of layout annotations for the "Residential Tenancy Databases Final Report". This likely serves as ground truth or context for layout-aware extraction tasks.

## 🛠️ Getting Started

### Prerequisites

- Python 3.x
- `openai` Python library: `pip install openai`

### Running the Test

To run the DeepSeek extraction test:

```powershell
python test_deepseek.py
```

*Note: Ensure you have a valid DeepSeek API key. The current test script has one hardcoded, but for security, it should be moved to an environment variable.*

## 🤝 Development Conventions

1.  **Extraction Schema**: Always aim for structured JSON output containing `title`, `heading hierarchy`, `metadata`, and `appendix references`.
2.  **Cost Monitoring**: Pay close attention to the `TOKEN USAGE` section in the output to evaluate the cost-effectiveness of different prompts and models.
3.  **Layout Awareness**: Use the provided `.json` annotation files to cross-reference text segments with their physical location in the original documents.
