import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field
from typing import List

load_dotenv()

print("Booting up the Enterprise Dual-Evaluator... ⚖️📊\n")

# 1. The Judge
judge_llm = ChatGroq(model="llama-3.1-8b-instant", api_key=os.environ.get("GROQ_API_KEY"))

# --- DEFINE THE STRICT FORMS ---

class ClaimList(BaseModel):
    claims: List[str] = Field(description="List of individual factual statements.")

class FaithfulnessGrade(BaseModel):
    status: str = Field(description="Classify as 'supported', 'unverifiable', or 'contradicted'.")
    reasoning: str = Field(description="Brief explanation of why.")

class RelevancyGrade(BaseModel):
    score_word: str = Field(description="Classify as 'perfect', 'partial', or 'unrelated'.")
    reasoning: str = Field(description="Brief explanation of how well it answers the question.")

# --- THE METRIC FUNCTIONS ---

def get_faithfulness_score(answer: str, context: str) -> float:
    print("-> [METRIC 1]: Testing Faithfulness (Hallucination Check)...")
    
    # Extract claims
    extractor = judge_llm.with_structured_output(ClaimList)
    prompt_extract = f"Break this text into individual factual claims: {answer}"
    claims = extractor.invoke(prompt_extract).claims
    
    verifier = judge_llm.with_structured_output(FaithfulnessGrade)
    total_score = 0.0
    total_claims = len(claims)
    
    for claim in claims:
        prompt_verify = f"Context: {context}\nClaim: {claim}\nIs this claim supported, unverifiable, or contradicted?"
        result = verifier.invoke(prompt_verify)
        
        status = result.status.lower()
        if "supported" in status:
            total_score += 1.0
        elif "contradicted" in status:
            total_score -= 1.0 # The Penalty!
            print(f"   🚨 PENALTY CAUGHT: '{claim}'")
            
    final_grade = max(0.0, total_score / total_claims) if total_claims > 0 else 0.0
    return final_grade

def get_relevancy_score(question: str, answer: str) -> float:
    print("-> [METRIC 2]: Testing Relevancy (Did it answer the question?)...")
    
    grader = judge_llm.with_structured_output(RelevancyGrade)
    prompt = f"""You are grading an exam. 
    Question asked: '{question}'
    Student's Answer: '{answer}'
    
    Did the student directly answer the question?
    - 'perfect': Directly and fully answers the question.
    - 'partial': Tangential, misses the core point, or rambles.
    - 'unrelated': Completely ignores the question.
    """
    
    result = grader.invoke(prompt)
    
    score_word = result.score_word.lower()
    if "perfect" in score_word:
        score = 1.0
    elif "partial" in score_word:
        score = 0.5
    else:
        score = 0.0
        
    print(f"   Target Lock: {score_word.upper()} | Reason: {result.reasoning}")
    return score

# --- THE REAL-WORLD TEST ---

# The human's actual question
test_question = "What is Apple doing to fix the supply chain shortages?"

# What Pinecone found (The Context)
test_context = "Because the Company currently obtains certain components from single or limited sources, the Company is subject to significant supply and pricing risks. The global semiconductor industry has experienced high demand and shortages."

# The Writer Robot's output
# Notice how this answer is 100% FAITHFUL to the text, but COMPLETELY FAILS to answer the question!
test_answer = "Apple is subject to significant supply and pricing risks because it obtains components from limited sources. There is currently a high demand and shortage in the global semiconductor industry."

print("=======================================")
print("RUNNING FULL PIPELINE EVALUATION")
print("=======================================\n")

faith_score = get_faithfulness_score(test_answer, test_context)
print("-" * 40)
rel_score = get_relevancy_score(test_question, test_answer)

print("\n=======================================")
print("🏆 ENTERPRISE RAG REPORT CARD 🏆")
print("=======================================")
print(f"Faithfulness (Truth):   {faith_score:.2f} / 1.00")
print(f"Answer Relevancy:       {rel_score:.2f} / 1.00")
print("=======================================")

# The Final Business Logic
if faith_score >= 0.8 and rel_score >= 0.8:
    print("🟢 SYSTEM STATUS: DEPLOY TO PRODUCTION")
else:
    print("🔴 SYSTEM STATUS: DO NOT DEPLOY. TWEAK PROMPTS.")
print("=======================================")