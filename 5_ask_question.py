import os
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone

load_dotenv()

# 1. Connect to our warehouse
pc = Pinecone(api_key=os.environ.get("PINECONE_API_KEY"))
index = pc.Index("financial-reports-free")

# 2. Wake up our free, local robot brain
print("Waking up the robot...")
model = SentenceTransformer('all-MiniLM-L6-v2')

# 3. The Question!
# You can change this to anything you want to ask about Apple
question = "What are the biggest risks to the supply chain and factories?"
print(f"\nAsking the filing cabinet: '{question}'")

# 4. Turn the question into math
question_math = model.encode(question).tolist()

# 5. Search the warehouse!
print("Searching for the best puzzle pieces...\n")
answers = index.query(
    vector=question_math,
    top_k=3, # Tell the robot to bring back the 3 best pieces it finds
    include_metadata=True # This tells Pinecone to give us the actual English text, not just the math
)

# 6. Show us what you found!
print("✨ *** THE ROBOT FOUND THESE PIECES: *** ✨\n")
for match in answers['matches']:
    # The score is like a percentage. 1.0 means a 100% perfect match.
    print(f"Score (How sure the robot is): {match['score']:.4f}")
    print(f"Text: {match['metadata']['text']}\n")
    print("-" * 60)