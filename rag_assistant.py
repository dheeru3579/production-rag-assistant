import os
from dotenv import load_dotenv
from pypdf import PdfReader
import chromadb
from google import genai

load_dotenv()

gemini_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


def read_pdf(file_path):
    reader = PdfReader(file_path)
    text = ""

    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"

    return text


def chunk_text(text, chunk_size=800, overlap=100):
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap

    return chunks


def build_vector_store(chunks):
    client = chromadb.Client()
    collection = client.get_or_create_collection(name="rag_pdf_collection")

    ids = [f"chunk_{i}" for i in range(len(chunks))]

    collection.add(
        documents=chunks,
        ids=ids
    )

    return collection


def ask_question(collection, question):
    results = collection.query(
        query_texts=[question],
        n_results=2
    )

    retrieved_chunks = results["documents"][0]
    context = "\n\n".join(retrieved_chunks)

    prompt = f"""
You are a helpful RAG assistant.

Answer the question using only the context below.
If the answer is not available in the context, say:
"I don't know based on the provided PDF."

Context:
{context}

Question:
{question}
"""

    response = gemini_client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )

    return response.text, retrieved_chunks


def main():
    pdf_text = read_pdf("data/sample.pdf")
    chunks = chunk_text(pdf_text)

    print(f"PDF loaded successfully. Total chunks: {len(chunks)}")

    collection = build_vector_store(chunks)

    while True:
        question = input("\nAsk a question from the PDF or type 'exit': ")

        if question.lower() == "exit":
            break

        answer, sources = ask_question(collection, question)

        print("\nAnswer:")
        print(answer)

        print("\nSource Chunks Used:")
        for i, chunk in enumerate(sources, start=1):
            print(f"\n--- Source Chunk {i} ---")
            print(chunk[:500])


if __name__ == "__main__":
    main()