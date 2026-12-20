# Policy Assistant (2-Agent RAG)

A lightweight Policy Assistant built with **Python**, **ChromaDB**, **sentence-transformers (`all-MiniLM-L6-v2`)**, **pypdf**, and **Groq**.

## Policy Document Source
- **HR Policy (Rikalp Capital Private Limited):** https://rikalp.in/wp-content/uploads/2024/07/HR-Policy.pdf
- Stored locally at [data/HR-Policy.pdf](file:///d:/project/Policy%20Assistant/data/HR-Policy.pdf).

## How It Works
1. **Ingest (`ingest.py`)**: Extracts text page-by-page from PDF files in `data/`, splits it into overlapping chunks with `source` and `page` metadata, embeds with `all-MiniLM-L6-v2`, and stores them in ChromaDB.
2. **Agent 1 — Answerer (`agents.py`)**: Retrieves the top 3 most relevant chunks and writes an answer citing the page number for every claim. If the chunks do not contain the answer, it refuses instead of guessing.
3. **Agent 2 — Checker (`agents.py`)**: Audits every statement and page citation in Agent 1's answer against the exact same 3 chunks. If any claim is unsupported or mis-cited, it sends structured feedback back to Agent 1 to revise.

## Quickstart

1. **Create a virtual environment & install dependencies:**
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. **Configure Groq API key:**
   Copy `.env.example` to `.env` and set your `GROQ_API_KEY`.

3. **Ingest the HR Policy PDF:**
   ```bash
   python ingest.py --reset
   ```

4. **Ask Questions:**
   ```bash
   python main.py
   ```

   **Example — Answerable by `HR-Policy.pdf`:**
   ```bash
   python main.py -q "How many Earned Leaves and Casual Leaves are regular employees entitled to per calendar year, and what is the carry-forward limit?"
   ```

   **Example — Cannot be answered by `HR-Policy.pdf` (tests anti-hallucination & Checker):**
   ```bash
   python main.py -q "What is the company's monthly home-office internet reimbursement limit in USD, and does it cover Starlink subscriptions?"
   ```
