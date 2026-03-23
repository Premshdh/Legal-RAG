import os
import re
import json
import hashlib
from pathlib import Path
import fitz  # PyMuPDF
from langchain_google_genai import ChatGoogleGenerativeAI

class PDFSectionExtractor:
    """
    Streams a PDF (or a folder of PDFs) to an LLM in small, overlapping page windows.
    The LLM extracts section records matching the schema and we live-append them to JSON.
    """

    def __init__(
        self,
        pdf_input,                 # str | Path -> a single .pdf path OR a folder containing .pdf files
        output_json="output.json", # array JSON (rewritten each append)
        output_jsonl="output.jsonl",# JSON Lines for true append
        api_key=None,              # Google API key; if None, uses env GOOGLE_API_KEY
        model_name="gemini-2.5-flash",
        window_size=2,             # number of pages per chunk
        stride=1                   # move by this many pages each step
    ):
        self.pdf_input = Path(pdf_input)
        self.output_json = Path(output_json)
        self.output_jsonl = Path(output_jsonl)
        self.window_size = max(1, int(window_size))
        self.stride = max(1, int(stride))

        # LLM
        if api_key is None:
            api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("Google API key not provided. Set GOOGLE_API_KEY env var or pass api_key.")

        self.llm = ChatGoogleGenerativeAI(model=model_name, google_api_key=api_key)

        # Schema (section may be string or integer)
        self.schema = {
            "chapter_number": "integer",
            "chapter_name": "string",
            "section_name": "string",
            "section": "string/integer",
            "content": "string",
            "illustrations": "string"
        }

        # Prepare outputs
        if not self.output_json.exists():
            with open(self.output_json, "w", encoding="utf-8") as f:
                json.dump([], f, ensure_ascii=False, indent=4)
        # JSONL is appended to; file can be empty/non-existent

        # For simple de-dup within a single run
        self._seen = set()  # holds hashes of records we already appended

    # ---------- PDF handling ----------

    def extract_text_pages(self, pdf_path: Path):
        doc = fitz.open(str(pdf_path))
        pages = []
        for i, page in enumerate(doc):
            # You can tweak the extractor mode if needed: page.get_text("text")
            txt = page.get_text()
            # Strip obvious running headers/footers like bare page numbers:
            # (light touch; tune as you like)
            txt = re.sub(r"\n?\s*Page\s*\d+\s*\n?", "\n", txt, flags=re.I)
            txt = re.sub(r"\n?\s*\d+\s*\n?$", "\n", txt)
            pages.append(txt.strip())
        return pages

    # ---------- Prompt + LLM ----------

    def _build_prompt(self, chunk_pages, file_name, start_page_idx):
        # Nicely label the pages so the model understands boundaries
        pages_block = []
        for offset, ptxt in enumerate(chunk_pages):
            pages_block.append(f"--- PAGE {start_page_idx + offset + 1} ---\n{ptxt}")
        pages_text = "\n\n".join(pages_block)

        schema_json = json.dumps(self.schema, ensure_ascii=False, indent=2)

        prompt = f"""
You are an information extraction assistant.

You will be given a small slice of a PDF (1–{self.window_size} pages) from the document "{file_name}".
Extract every **section** you can confidently identify within this slice and return them as a **JSON array**.
Each object must use **exactly** these keys and data types:

{schema_json}

Notes & rules:
- Output **only** a JSON array: `[{{...}}, {{...}}]`. No extra text, no code fences.
- `section` may be a string or an integer (whichever appears in the text).
- If a field is clearly missing, use `null`.
- Merge wrapped lines into paragraphs; remove obvious headers/footers.
- Keep `content` concise but complete for the portion present in this slice.
- Do **not** invent data.
- If this slice contains no identifiable sections, return `[]`.

Now extract from the pages below:

{pages_text}
"""
        return prompt

    def _parse_llm_json(self, text):
        """
        Be forgiving: strip code fences and grab the first valid JSON array or object.
        Always return a list of dicts.
        """
        if not text:
            return []

        # Remove code fences if present
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.I)

        # If it's a dict, wrap into a list; if it's already a list, parse as is.
        try:
            obj = json.loads(text)
            if isinstance(obj, dict):
                return [obj]
            elif isinstance(obj, list):
                return obj
        except json.JSONDecodeError:
            pass

        # Try to extract the first JSON array substring
        array_match = re.search(r"\[\s*\{.*\}\s*\]", text, flags=re.S)
        if array_match:
            try:
                return json.loads(array_match.group(0))
            except json.JSONDecodeError:
                pass

        # Try first JSON object
        obj_match = re.search(r"\{\s*\".*?\}\s*", text, flags=re.S)
        if obj_match:
            try:
                return [json.loads(obj_match.group(0))]
            except json.JSONDecodeError:
                pass

        return []

    # ---------- Output handling ----------

    def _record_signature(self, rec: dict):
        """
        Crude but useful duplicate filter across overlapping windows.
        Uses a hash of stable keys and first 80 chars of content.
        """
        key_parts = [
            str(rec.get("chapter_number")),
            str(rec.get("chapter_name")),
            str(rec.get("section_name")),
            str(rec.get("section")),
            (rec.get("content") or "")[:80]
        ]
        h = hashlib.sha256("||".join(key_parts).encode("utf-8")).hexdigest()
        return h

    def _append_live(self, records):
        # Read current JSON array
        try:
            with open(self.output_json, "r", encoding="utf-8") as f:
                arr = json.load(f)
                if not isinstance(arr, list):
                    arr = []
        except Exception:
            arr = []

        new_count = 0
        for rec in records:
            # Ensure exactly the schema keys (keep order)
            ordered = {
                "chapter_number": rec.get("chapter_number"),
                "chapter_name": rec.get("chapter_name"),
                "section_name": rec.get("section_name"),
                "section": rec.get("section"),
                "content": rec.get("content"),
                "illustrations": rec.get("illustrations"),
            }

            sig = self._record_signature(ordered)
            if sig in self._seen:
                continue
            self._seen.add(sig)

            # Append to JSON array file
            arr.append(ordered)

            # Also append to JSONL for true streaming
            with open(self.output_jsonl, "a", encoding="utf-8") as fjl:
                fjl.write(json.dumps(ordered, ensure_ascii=False) + "\n")

            new_count += 1
            print(f"✅ Appended: {ordered.get('chapter_name') or '[Chapter ?]'} → {ordered.get('section_name') or '[Section ?]'}", flush=True)

        # Rewrite array JSON
        with open(self.output_json, "w", encoding="utf-8") as f:
            json.dump(arr, f, ensure_ascii=False, indent=4)

        return new_count

    # ---------- Main processing ----------

    def _process_pdf_file(self, pdf_file: Path):
        print(f"Processing: {pdf_file.name}", flush=True)
        pages = self.extract_text_pages(pdf_file)
        n = len(pages)
        if n == 0:
            print("⚠ No text pages found.")
            return

        start = 0
        while start < n:
            end = min(start + self.window_size, n)
            chunk_pages = pages[start:end]

            prompt = self._build_prompt(chunk_pages, pdf_file.name, start_page_idx=start)
            resp = self.llm.invoke(prompt)

            records = self._parse_llm_json(getattr(resp, "content", ""))
            count = self._append_live(records)

            print(f"… window pages {start+1}–{end}: extracted {len(records)}, appended {count}\n", flush=True)

            start += self.stride

    def run(self):
        if self.pdf_input.is_file() and self.pdf_input.suffix.lower() == ".pdf":
            self._process_pdf_file(self.pdf_input)
        elif self.pdf_input.is_dir():
            for pdf in sorted(self.pdf_input.glob("*.pdf")):
                self._process_pdf_file(pdf)
        else:
            raise ValueError("pdf_input must be a .pdf file or a folder containing .pdf files.")


if __name__ == "__main__":
    extractor = PDFSectionExtractor(
        pdf_input=r"legal.pdf",   # <- put your PDF path or a folder path here
        output_json="output.json",
        output_jsonl="output.jsonl",
        api_key="AIzaSyBMwlZv6hOo0NKkFExUfuH4YgfXlYEUCSY",                  # or set env var GOOGLE_API_KEY
        model_name="gemini-2.5-flash",
        window_size=2,   # pages per chunk
        stride=1         # slide by one page (no gaps)
    )
    extractor.run()
