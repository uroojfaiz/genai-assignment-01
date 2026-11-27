
import os
import numpy as np
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pinecone import Pinecone
from openai import OpenAI

# ==========================================
# LOAD ENVIRONMENT VARIABLES
# ==========================================

folder = Path(__file__).parent

# BanoQabil project's environment
load_dotenv(folder / ".env")

# Existing Groq key from transcription_rag
groq_env = folder.parent / "transcription_rag" / ".env"
load_dotenv(groq_env, override=False)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")

# Groq key is saved as OPENAI_API_KEY
GROQ_API_KEY = (
    os.getenv("GROQ_API_KEY")
    or os.getenv("OPENAI_API_KEY")
)

if not all([GEMINI_API_KEY, PINECONE_API_KEY, GROQ_API_KEY]):
    raise ValueError(
        "Gemini, Pinecone ya Groq API key missing hai."
    )

# ==========================================
# CONFIGURATION
# ==========================================

INDEX_NAME = "banoqabil-fm"
NAMESPACE = "banoqabil-website"

EMBED_MODEL = "gemini-embedding-001"
CHAT_MODEL = "openai/gpt-oss-20b"

DIMENSION = 768
TOP_K = 4

# ==========================================
# INITIALIZE CLIENTS
# ==========================================

gemini_client = genai.Client(
    api_key=GEMINI_API_KEY
)

groq_client = OpenAI(
    api_key=GROQ_API_KEY,
    base_url="https://api.groq.com/openai/v1"
)

pc = Pinecone(
    api_key=PINECONE_API_KEY
)

index = pc.Index(INDEX_NAME)

# ==========================================
# CREATE QUESTION EMBEDDING
# ==========================================

def get_embedding(question):

    response = gemini_client.models.embed_content(
        model=EMBED_MODEL,
        contents=question,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY",
            output_dimensionality=DIMENSION
        )
    )

    vector = np.array(
        response.embeddings[0].values,
        dtype=np.float32
    )

    norm = np.linalg.norm(vector)

    if norm != 0:
        vector = vector / norm

    return vector.tolist()


# ==========================================
# RETRIEVE INFORMATION FROM PINECONE
# ==========================================

def retrieve_information(question):

    query_vector = get_embedding(question)

    results = index.query(
        vector=query_vector,
        top_k=TOP_K,
        include_metadata=True,
        namespace=NAMESPACE
    )

    context_parts = []
    sources = []

    for match in results.matches:

        metadata = match.metadata or {}

        chunk = (
            metadata.get("text")
            or metadata.get("content")
            or metadata.get("chunk")
            or ""
        )

        source = (
            metadata.get("source")
            or metadata.get("url")
            or metadata.get("page")
            or "BanoQabil Website"
        )

        if chunk:
            context_parts.append(str(chunk))

        if source and str(source) not in sources:
            sources.append(str(source))

    context = "\n\n".join(context_parts)

    return context, sources


# ==========================================
# GENERATE ANSWER USING GROQ
# ==========================================

def get_answer(question):

    context, sources = retrieve_information(question)

    if not context:

        return (
            "Mujhe BanoQabil website ke available data mein "
            "is sawal ka exact jawab nahi mila."
        )

    system_prompt = """
You are a helpful BanoQabil website assistant.

Instructions:

1. Answer using ONLY the provided context.
2. Reply in the same language as the user's question.
3. Give direct, natural and conversational answers.
4. Never invent names, facts, dates or numbers.
5. Do not show metadata, raw chunks or similarity scores.
6. If the answer is unavailable, clearly say that the
   exact information is not available in the provided data.
7. Keep answers clear and concise.
"""

    try:

        response = groq_client.chat.completions.create(
            model=CHAT_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": (
                        f"WEBSITE CONTEXT:\n{context}\n\n"
                        f"USER QUESTION:\n{question}"
                    )
                }
            ],
            temperature=0.2
        )

        answer = response.choices[0].message.content

        if not answer:
            answer = "Maazrat, jawab generate nahi ho saka."

    except Exception as error:

        print("\nGroq API Error:", str(error))

        answer = (
            "Maazrat, AI answer service filhal unavailable hai."
        )

    if sources:
        answer += "\n\nSources:\n" + "\n".join(sources)

    return answer


# ==========================================
# MAIN CHATBOT
# ==========================================

def main():

    print("=" * 45)
    print("       BanoQabil RAG Assistant")
    print("       Gemini + Pinecone + Groq")
    print("=" * 45)

    print("Question poochein.")
    print("Band karne ke liye 'exit' likhein.\n")

    while True:

        question = input("You: ").strip()

        if question.lower() == "exit":

            print("Assistant: Allah Hafiz!")
            break

        if not question:

            print("Assistant: Please question enter karein.\n")
            continue

        try:

            answer = get_answer(question)

            print("\nAssistant:", answer, "\n")

        except Exception as error:

            print("\nError:", str(error))
            print("Assistant: Abhi jawab hasil nahi ho saka.\n")


if __name__ == "__main__":
    main()
