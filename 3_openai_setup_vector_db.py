# 3_setup_vector_db.py
import os
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

# 1. Initialize our connection to Pinecone
pc = Pinecone(api_key=os.environ.get("PINECONE_API_KEY"))

# 2. Give our index a name
index_name = "financial-reports-index"

# 3. Check if the index already exists. If not, create a new one!
if index_name not in pc.list_indexes().names():
    print(f"Creating a new index: {index_name}...")
    pc.create_index(
        name=index_name,
        # 1536 is the magic number of dimensions OpenAI uses for its coordinates
        dimension=1536, 
        # 'cosine' means we measure how close items are by the angle of their vectors
        metric="cosine", 
        spec=ServerlessSpec(
            cloud="aws",
            region="us-east-1" # Free tier region
        )
    )
    print("Index created successfully!")
else:
    print(f"Index '{index_name}' already exists and is ready to use.")