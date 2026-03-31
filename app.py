import ollama
from pymongo import MongoClient
from pymongo.operations import SearchIndexModel
import time

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

#config
MONGO_URI = ""
DB_NAME = "rag_database"
COLLECTION_NAME = "pdf_chunks"
INDEX_NAME = "embed_index"
EMBED_MODEL = "nomic-embed-text"
LLM_MODEL = "llama3.2"
PDF_PATH = "account_report.pdf"
client = MongoClient(MONGO_URI)
collection = client[DB_NAME][COLLECTION_NAME]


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
        chunk_size=400,
        chunk_overlap=50
    )

    return splitter.split_documents(data)


def ingest_pdf():
    print("Loading PDF...")
    documents = load_and_split_pdf(PDF_PATH)

    docs_to_insert = []

    print("Creating embeddings...")
    for doc in documents:
        docs_to_insert.append({
            "text": doc.page_content,
            "embedding": get_embedding(doc.page_content)
        })

    print("Inserting into MongoDB...")
    collection.delete_many({})  # clear old data
    collection.insert_many(docs_to_insert)

    print("Data ingestion complete!")


def create_vector_index():
    print("Creating vector index...")

    index_model = SearchIndexModel(
        definition={
            "fields": [
                {
                    "type": "vector",
                    "path": "embedding",
                    "numDimensions": 768,   # IMPORTANT for Ollama
                    "similarity": "cosine"
                }
            ]
        },
        name=INDEX_NAME,
        type="vectorSearch"
    )

    try:
        collection.create_search_index(model=index_model)
    except Exception as e:
        print("Index may already exist:", e)

    # Wait until ready
    print("⏳ Waiting for index...")
    while True:
        indexes = list(collection.list_search_indexes(INDEX_NAME))
        if indexes and indexes[0].get("queryable"):
            break
        time.sleep(5)

    print("Index ready! ✅ ")


def search(query):
    query_embedding = get_embedding(query)

    pipeline = [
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
                "text": 1
            }
        }
    ]

    results = collection.aggregate(pipeline)
    return [doc["text"] for doc in results]


def ask_question(query):
    print(f"\n❓ Question: {query}")

    docs = search(query)
    context = "\n\n".join(docs)

    prompt = f"""
You are a helpful assistant.
Answer ONLY using the provided context.
If the answer is not in the context, say "I don't know".

Context:
{context}

Question:
{query}
"""

    response = ollama.chat(
        model=LLM_MODEL,
        messages=[
            {"role": "user", "content": prompt}
        ]
    )

    print("\n Answer:\n")
    print(response["message"]["content"])


if __name__ == "__main__":
    ingest_pdf()
    create_vector_index()

    while True:
        q = input("\nAsk a question (or type 'exit'): ")
        if q.lower() == "exit":
            break
        ask_question(q)