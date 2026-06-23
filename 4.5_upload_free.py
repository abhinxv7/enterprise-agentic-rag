import os
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone

load_dotenv()

# 1. Connect to Pinecone's new warehouse
pc = Pinecone(api_key=os.environ.get("PINECONE_API_KEY"))
index = pc.Index("financial-reports-free")

# 2. Boot up our FREE local embedding robot (it will download the first time you run it)
print("Warming up the local embedding model...")
model = SentenceTransformer('all-MiniLM-L6-v2')

# 3. Read our massive document
print("Reading document...")
with open("super_clean_apple_10k.txt", "r", encoding="utf-8") as f:
    document_text = f.read()

# Chop into chunks
chunks = [chunk.strip() for chunk in document_text.split("\n\n") if chunk.strip()]
print(f"Found {len(chunks)} chunks.")

# 4. Process and Upload!
batch_size = 50 

for i in range(0, len(chunks), batch_size):
    batch_chunks = chunks[i:i + batch_size]
    
    # Turn text into math USING OUR LOCAL FREE MODEL
    embeddings = model.encode(batch_chunks).tolist()
    
    vectors_to_upload = []
    for j, embedding in enumerate(embeddings):
        vectors_to_upload.append({
            "id": f"chunk_{i + j}",
            "values": embedding,
            "metadata": {"text": batch_chunks[j]} 
        })
    
    index.upsert(vectors=vectors_to_upload)
    print(f"Uploaded chunks {i} to {i + len(batch_chunks)}")

print("BINGO! All data uploaded for $0.00!")