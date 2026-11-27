import os
import json
import numpy as np
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types

# Project folder
folder = Path(__file__).parent

# Load API key
load_dotenv(folder / ".env")

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

# Read chunks
input_file = folder / "banoqabil_chunks.json"

with open(input_file, "r", encoding="utf-8") as file:
    chunks = json.load(file)

EMBEDDING_DIM = 768
embedded_data = []

print("Generating Gemini embeddings...")

for i, chunk in enumerate(chunks):
    result = client.models.embed_content(
        model="gemini-embedding-001",
        contents=chunk["text"],
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_DOCUMENT",
            output_dimensionality=EMBEDDING_DIM
        )
    )

    vector = np.array(result.embeddings[0].values)
    vector = (vector / np.linalg.norm(vector)).tolist()

    embedded_data.append({
        "id": f"banoqabil-{i}",
        "values": vector,
        "metadata": {
            "text": chunk["text"],
            "url": chunk["url"],
            "title": chunk["title"],
            "chunk_number": chunk["chunk_number"]
        }
    })

    print(f"Embedded {i + 1}/{len(chunks)}")

# Save embeddings
output_file = folder / "banoqabil_embeddings.json"

with open(output_file, "w", encoding="utf-8") as file:
    json.dump(embedded_data, file, ensure_ascii=False)

print("\nEmbedding generation complete!")
print("Total vectors:", len(embedded_data))
print("Saved:", output_file)