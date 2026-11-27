import os
import json
from pathlib import Path
from dotenv import load_dotenv
from pinecone import Pinecone

folder = Path(__file__).parent

load_dotenv(folder / ".env")

pc = Pinecone(
    api_key=os.getenv("PINECONE_API_KEY")
)

index = pc.Index("banoqabil-fm")

# Load embeddings
with open(
    folder / "banoqabil_embeddings.json",
    "r",
    encoding="utf-8"
) as file:
    data = json.load(file)

# Separate namespace for website data
namespace = "banoqabil-website"

print("Uploading BanoQabil website vectors...")

# Upload in batches
batch_size = 50

for i in range(0, len(data), batch_size):
    batch = data[i:i + batch_size]

    index.upsert(
        vectors=batch,
        namespace=namespace
    )

    print(f"Uploaded {min(i + batch_size, len(data))}/{len(data)}")

print("\nUpload completed!")

stats = index.describe_index_stats()

print("Total vectors:", stats.total_vector_count)
print("Namespace details:", stats.namespaces)