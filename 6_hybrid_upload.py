import os
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone, ServerlessSpec
from pinecone_text.sparse import BM25Encoder

load_dotenv()

# 1. Setup the new Hybrid Warehouse
pc = Pinecone(api_key=os.environ.get("PINECONE_API_KEY"))
index_name = "financial-reports-hybrid"

if index_name not in pc.list_indexes().names():
    print(f"Creating Hybrid Index: {index_name}...")
    pc.create_index(
        name=index_name,
        dimension=384, 
        metric="dotproduct", # <-- Hybrid search REQUIRES dotproduct
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )
index = pc.Index(index_name)

# 2. Read the document
print("Reading document...")
with open("super_clean_apple_10k.txt", "r", encoding="utf-8") as f:
    document_text = f.read()

chunks = [chunk.strip() for chunk in document_text.split("\n\n") if chunk.strip()]

# 3. Train the Keyword Dictionary (BM25) Direct Learning
print("Training the BM25 Keyword Dictionary (This takes a few seconds)...")
bm25 = BM25Encoder()
bm25.fit(chunks) # The robot reads everything to learn the vocabulary

# 4. Load the Vibe Engine (Dense)
print("Warming up the Vibe Engine...")
model = SentenceTransformer('all-MiniLM-L6-v2')

# 5. Upload both sets of math!
batch_size = 50 
print("Uploading Hybrid Data to Pinecone...")

for i in range(0, len(chunks), batch_size):
    batch_chunks = chunks[i:i + batch_size]
    
    # Get the "Vibes" (Dense Math)
    dense_math = model.encode(batch_chunks).tolist()
    
    # Get the "Keywords" (Sparse Math)
    sparse_math = bm25.encode_documents(batch_chunks)
    
    vectors_to_upload = []
    for j in range(len(batch_chunks)):
        
        # THE BOUNCER: Only add the chunk if BM25 actually found useful keywords!
        if len(sparse_math[j]["values"]) > 0:
            vectors_to_upload.append({
                "id": f"chunk_{i + j}",
                "values": dense_math[j],
                "sparse_values": sparse_math[j], 
                "metadata": {"text": batch_chunks[j]} 
            })
        else:
            pass # We silently skip this junk piece!
    
    # Only upload if our bouncer actually let some chunks through
    if len(vectors_to_upload) > 0:
        index.upsert(vectors=vectors_to_upload)
        print(f"Uploaded hybrid batch {i} to {i + len(batch_chunks)}")

print("BINGO! Hybrid Database Fully Loaded!")