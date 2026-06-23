import os
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

load_dotenv()
pc = Pinecone(api_key=os.environ.get("PINECONE_API_KEY"))

# Give it a new name
index_name = "financial-reports-free"

if index_name not in pc.list_indexes().names():
    print(f"Creating a new free-tier index: {index_name}...")
    pc.create_index(
        name=index_name,
        dimension=384, # <-- THIS IS THE MAGIC CHANGE FOR OUR FREE MODEL!
        metric="cosine", 
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )
    print("New Index created successfully!")
else:
    print("Index already exists!")