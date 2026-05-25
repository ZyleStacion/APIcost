from openai import OpenAI
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com"
)

prompt = """
You are an AI extraction system for legal publishing documents.

Extract:
- title
- heading hierarchy
- metadata
- appendix references

Return JSON format.

Text:

Victorian Law Reform Commission
Recklessness Report
May 2024

Chapter 1: Introduction

1.1 Background

The Commission reviewed the interpretation of recklessness.

Appendix A – Consultation Summary
"""

response = client.chat.completions.create(
    model="deepseek-v4-pro",
    messages=[
        {
            "role": "user",
            "content": prompt
        }
    ]
)

print(response.choices[0].message.content)

print("\n--- TOKEN USAGE ---")
print(response.usage)
