import os
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone
from pinecone_text.sparse import BM25Encoder
from groq import Groq

load_dotenv()

# 1. Connect to our Hybrid Warehouse
pc = Pinecone(api_key=os.environ.get("PINECONE_API_KEY"))
index = pc.Index("financial-reports-hybrid")

# 2. Wake up our Local Math Models
print("Waking up the local models...")
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

# Note: In a real production app, you'd load the exact same BM25 dictionary 
# you trained in step 6. For this quick test, we'll initialize a fresh one.
bm25 = BM25Encoder()
bm25.fit(["semiconductor shortage supply chain manufacturing chips"]) 

# 3. Connect to our Free Llama-3 Brain
llm_client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

# 4. The Lazy Human Question
user_question = "Did they have problems getting chips or parts?"
print(f"\n👨‍💻 USER ASKS: '{user_question}'")

# --- THE HyDE MAGIC STARTS HERE ---

# 5. Ask Llama-3 to guess the answer using formal financial language
print("🤖 LLAMA-3 IS GUESSING THE ANSWER...")
prompt = f"Pretend you are a financial analyst. Write a 3-sentence formal paragraph answering this question: '{user_question}'. Do not say 'I think' or 'Here is a guess'. Just write the formal facts as if they were true."

chat_completion = llm_client.chat.completions.create(
    messages=[{"role": "user", "content": prompt}],
    model="llama-3.1-8b-instant",
)
fake_answer = chat_completion.choices[0].message.content

print(f"\n📝 THE FAKE 'HyDE' DOCUMENT:\n{fake_answer}\n")

# 6. Turn the FAKE ANSWER into math (Not the user's question!)
dense_math = embedding_model.encode(fake_answer).tolist()
sparse_math = bm25.encode_queries(fake_answer)

# 7. Search the cabinet using the fake answer!
print("🔍 SEARCHING PINECONE USING THE FAKE DOCUMENT...\n")
answers = index.query(
    vector=dense_math,
    sparse_vector=sparse_math,
    top_k=2,
    include_metadata=True
)

print("✨ *** THE ACTUAL DOCUMENTS FOUND: *** ✨\n")
for match in answers['matches']:
    print(f"Score: {match['score']:.4f}")
    print(f"Text: {match['metadata']['text']}\n")
    print("-" * 60)