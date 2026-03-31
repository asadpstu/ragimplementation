import os
import time
import logging
import hashlib
import ollama

from pymongo import MongoClient
from pymongo.operations import SearchIndexModel

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


# CONFIG
MONGO_URI = ""
DB_NAME = "rag_hybrid_db"
COLLECTION_NAME = "documents"
INDEX_NAME = "vector_index"
EMBED_MODEL = "nomic-embed-text"
LLM_MODEL = "llama3.2"
PDF_FOLDER = "./pdfs"
logging.basicConfig(level=logging.INFO)
client = MongoClient(MONGO_URI)
collection = client[DB_NAME][COLLECTION_NAME]


def get_file_hash(file_path):
    with open(file_path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def get_embedding(text):
    response = ollama.embed(
        model=EMBED_MODEL,
        input=text
    )
    return response["embeddings"][0]


def load_and_split_pdf(file_path):
    loader = PyPDFLoader(file_path)
    data = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    return splitter.split_documents(data)


def ingest_all_pdfs():
    logging.info("Scanning PDF folder...")

    pdf_files = [f for f in os.listdir(PDF_FOLDER) if f.endswith(".pdf")]

    for pdf_file in pdf_files:
        file_path = os.path.join(PDF_FOLDER, pdf_file)
        file_hash = get_file_hash(file_path)

        existing = collection.find_one({"source": pdf_file})

        if existing and existing.get("file_hash") == file_hash:
            logging.info(f"Skipping unchanged file: {pdf_file}")
            continue

        if existing:
            logging.info(f"♻️ Updating file: {pdf_file}")
            collection.delete_many({"source": pdf_file})

        logging.info(f"Processing: {pdf_file}")

        documents = load_and_split_pdf(file_path)

        docs_to_insert = []

        for doc in documents:
            docs_to_insert.append({
                "text": doc.page_content,
                "embedding": get_embedding(doc.page_content),
                "source": pdf_file,
                "file_hash": file_hash
            })

        collection.insert_many(docs_to_insert)
        logging.info(f"✅ Done: {pdf_file}")

    logging.info("All PDFs processed!")


def create_indexes():
    logging.info("Checking indexes...")

    # TEXT INDEX (keyword search)
    try:
        collection.create_index([("text", "text")])
        logging.info("✅ Text index ready")
    except Exception as e:
        logging.info(f"ℹ️ Text index exists: {e}")

    # VECTOR INDEX
    try:
        existing = list(collection.list_search_indexes())
        if any(idx["name"] == INDEX_NAME for idx in existing):
            logging.info("✅ Vector index exists")
            return

        index_model = SearchIndexModel(
            definition={
                "fields": [
                    {
                        "type": "vector",
                        "path": "embedding",
                        "numDimensions": 768,
                        "similarity": "cosine"
                    }
                ]
            },
            name=INDEX_NAME,
            type="vectorSearch"
        )

        collection.create_search_index(model=index_model)

        logging.info("⏳ Waiting for vector index...")

        while True:
            indexes = list(collection.list_search_indexes(INDEX_NAME))
            if indexes and indexes[0].get("queryable"):
                break
            time.sleep(5)

        logging.info("✅ Vector index ready!")

    except Exception as e:
        logging.info(f"Vector index issue: {e}")


def hybrid_search(query):
    query_embedding = get_embedding(query)

    # VECTOR SEARCH
    vector_pipeline = [
        {
            "$vectorSearch": {
                "index": INDEX_NAME,
                "queryVector": query_embedding,
                "path": "embedding",
                "numCandidates": 200,
                "limit": 5
            }
        },
        {
            "$project": {
                "_id": 0,
                "text": 1,
                "source": 1,
                "score": {"$meta": "vectorSearchScore"}
            }
        }
    ]

    vector_results = list(collection.aggregate(vector_pipeline))

    # KEYWORD SEARCH
    keyword_results = list(collection.find(
        {"$text": {"$search": query}},
        {
            "_id": 0,
            "text": 1,
            "source": 1,
            "score": {"$meta": "textScore"}
        }
    ).limit(5))

    # MERGE
    combined = vector_results + keyword_results

    seen = set()
    unique = []

    for doc in combined:
        if doc["text"] not in seen:
            seen.add(doc["text"])
            unique.append(doc)

    return unique[:10]


def ask_question(query):
    logging.info(f"❓ Question: {query}")
    results = hybrid_search(query)

    if not results:
        print("❌ No results found")
        return

    context = "\n\n".join([doc["text"] for doc in results])

    prompt = f"""
You are a helpful assistant.

Answer ONLY using the provided context.
If not found, say "I don't know".

Context:
{context}

Question:
{query}
"""

    response = ollama.chat(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}]
    )

    print("\n🤖 Answer:\n")
    print(response["message"]["content"])

    print("\n📚 Sources:\n")
    for doc in results:
        print(f"- {doc['source']}")


if __name__ == "__main__":
    create_indexes()       # run once (safe)
    ingest_all_pdfs()      # ingest PDFs

    while True:
        q = input("\nAsk a question (or type 'exit'): ")

        if q.lower() == "exit":
            break

        ask_question(q)