import json
from pathlib import Path

folder = Path(__file__).parent

input_file = folder / "banoqabil_data.json"
output_file = folder / "banoqabil_chunks.json"

with open(input_file, "r", encoding="utf-8") as file:
    pages = json.load(file)

chunks = []

chunk_size = 1000
overlap = 150

for page in pages:
    content = page["content"]
    start = 0
    chunk_number = 0

    while start < len(content):
        end = start + chunk_size
        chunk_text = content[start:end].strip()

        if chunk_text:
            chunks.append({
                "text": chunk_text,
                "url": page["url"],
                "title": page["title"],
                "chunk_number": chunk_number
            })

        start += chunk_size - overlap
        chunk_number += 1

with open(output_file, "w", encoding="utf-8") as file:
    json.dump(chunks, file, ensure_ascii=False, indent=4)

print("Chunk preparation complete!")
print("Total chunks:", len(chunks))
print("Saved file:", output_file)