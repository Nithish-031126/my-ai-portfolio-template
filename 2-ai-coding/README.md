# 2-ai-coding

Extracts **Name | Company Name | Billing Amount** from invoice emails using Groq (LLM) and a Streamlit UI running on localhost.

## Files
- `file_extract.py` - Streamlit app (Groq + Streamlit, runs on localhost)
- `log.md` - results table: NAME | COMPANY NAME | PAYMENT
- `sample_invoices/` - 5 sample invoice mails (invoice_1.txt ... invoice_5.txt)
- `requirements.txt`

## Setup
```bash
pip install -r requirements.txt
set GROQ_API_KEY=your_key_here      # Windows CMD
# $env:GROQ_API_KEY="your_key_here" # PowerShell
streamlit run file_extract.py
```
Open http://localhost:8501
