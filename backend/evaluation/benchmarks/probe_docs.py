import os
import sys
from pathlib import Path
import fitz

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

folder = Path(r"C:\Users\zypny\Downloads\Rag Real")

def probe_all():
    docs = sorted(list(folder.glob("*.pdf")))
    for doc_path in docs:
        doc = fitz.open(doc_path)
        print(f"\n{'='*70}")
        print(f"DOCUMENT: {doc_path.name} ({len(doc)} pages)")
        print(f"{'='*70}")
        # print first page text sample
        p1 = doc[0].get_text()[:400].replace('\n', ' ')
        print(f"Page 1 sample: {p1}")
        
        # sample middle page
        mid = len(doc) // 2
        pmid = doc[mid].get_text()[:400].replace('\n', ' ')
        print(f"Page {mid+1} sample: {pmid}")

if __name__ == "__main__":
    probe_all()
