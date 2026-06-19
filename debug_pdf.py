import fitz
from pathlib import Path

path = "data/manual.pdf"
doc = fitz.open(path)
print(f"Pages: {len(doc)}")
for i, page in enumerate(doc):
    text = page.get_text("text")
    print(f"--- Page {i+1} ---")
    print(text[:200] + "...")
    print(f"Length: {len(text)}")
