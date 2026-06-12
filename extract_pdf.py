from pathlib import Path
from pypdf import PdfReader

pdf_path = Path(r'C:\Users\msi\Downloads\Mini Project Phase 2.pdf')
reader = PdfReader(pdf_path)
print('PAGE COUNT', len(reader.pages))
for i, page in enumerate(reader.pages[:10], start=1):
    text = page.extract_text() or ''
    print(f'--- PAGE {i} ---')
    print(text)
    print('\n')
