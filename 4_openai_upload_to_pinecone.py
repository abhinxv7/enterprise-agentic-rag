# 4_upload_to_pinecone.py
import os
from dotenv import load_dotenv
from openai import OpenAI
from pinecone import Pinecone

load_dotenv()

# Initialize our cloud connections
openai_client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
pc = Pinecone(api_key=os.environ.get("PINECONE_API_KEY"))
index = pc.Index("financial-reports-index")

# 1. Read our clean Markdown document
print("Reading clean document...")
with open("super_clean_apple_10k.txt", "r", encoding="utf-8") as f:
    document_text = f.read()

# 2. Break the document into paragraphs/chunks manually for this step
# (Later we will upgrade this to true semantic chunk loops)
chunks = [chunk.strip() for chunk in document_text.split("\n\n") if chunk.strip()]
print(f"Found {len(chunks)} text chunks to process.")

# 3. Process and upload in small batches
batch_size = 20
print("Turning chunks into math and uploading to Pinecone...")

for i in range(0, len(chunks), batch_size):
    batch_chunks = chunks[i:i + batch_size]
    
    # Get coordinates (embeddings) from OpenAI
    response = openai_client.embeddings.create(
        input=batch_chunks,
        model="text-embedding-3-small"
    )
    
    # Prepare the payload for Pinecone
    vectors_to_upload = []
    for j, chunk_data in enumerate(response.data):
        chunk_text = batch_chunks[j]
        chunk_id = f"id_{i + j}"
        
        vectors_to_upload.append({
            "id": chunk_id,
            "values": chunk_data.embedding,
            # We save the actual raw text as metadata so Pinecone can hand it back to us later
            "metadata": {"text": chunk_text} 
        })
    
    # Send this batch to the cloud!
    index.upsert(vectors=vectors_to_upload)
    print(f"Uploaded batch {i // batch_size + 1}")

print("All chunks successfully vectorized and stored in Pinecone!")