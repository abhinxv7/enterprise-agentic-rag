import os
from dotenv import load_dotenv
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy
from langchain_groq import ChatGroq
from langchain_community.embeddings import HuggingFaceEmbeddings

load_dotenv()

print("Preparing the RAGAS Evaluation Teacher... 📝")

# 1. Give the Teacher a Brain (Our free Groq model and local math model)
# We use LangChain wrappers here because RAGAS requires them to talk to the AI
teacher_llm = ChatGroq(model="llama-3.1-8b-instant", api_key=os.environ.get("GROQ_API_KEY"))
teacher_embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# 2. The Test Data
# Imagine we ran our LangGraph team from Step 9 and these were the results.
# We put them into a strict "Dataset" format so the Teacher can read them.
data_samples = {
    "question": ["What are the risks to the supply chain?"],
    
    # What the Writer outputted
    "answer": ["The company faces significant supply and pricing risks because it obtains certain components from single or limited sources. The global semiconductor industry has experienced high demand and shortages, affecting component availability."],
    
    # What the Fetcher grabbed from Pinecone
    "contexts": [
        ["Because the Company currently obtains certain components from single or limited sources, the Company is subject to significant supply and pricing risks. Many components, including those that are available from multiple sources, are at times subject to industry-wide shortages..."]
    ],
}

dataset = Dataset.from_dict(data_samples)

print("\nGrading the LangGraph Team's performance...")
print("(The Teacher AI is analyzing the text. This takes a few seconds...)\n")

# 3. Grade the Test!
# We are testing for Faithfulness (No Hallucinations) and Relevancy (Did it answer the question?)
score = evaluate(
    dataset,
    metrics=[faithfulness, answer_relevancy],
    llm=teacher_llm,
    embeddings=teacher_embeddings
)

# 4. Print the final Report Card!
df = score.to_pandas()
print("=======================================")
print("🏆 ENTERPRISE RAG REPORT CARD 🏆")
print("=======================================")
print(f"Faithfulness Score:    {df['faithfulness'][0]:.4f} (1.0 = 0% Hallucinations)")
print(f"Answer Relevancy Score:{df['answer_relevancy'][0]:.4f} (1.0 = Perfect Answer)")
print("=======================================")