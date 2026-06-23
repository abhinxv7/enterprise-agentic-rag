import os
from typing import TypedDict
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, END
from langchain_community.tools.tavily_search import TavilySearchResults

load_dotenv()

print("Booting up the AI Team... 🤖💼\n")

# --- 1. SETUP THE TOOLS ---
pc = Pinecone(api_key=os.environ.get("PINECONE_API_KEY"))
index = pc.Index("financial-reports-free")
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
llm = ChatGroq(model="llama-3.1-8b-instant", api_key=os.environ.get("GROQ_API_KEY"))
web_search_tool = TavilySearchResults(k=3)

class Grade(BaseModel):
    binary_score: str = Field(description="Answer 'yes' if relevant, 'no' if not.")
grader_robot = llm.with_structured_output(Grade)

# --- 2. DEFINE THE CLIPBOARD (The State) ---
class GraphState(TypedDict):
    question: str
    document: str
    source: str # To tell us where the info came from!
    final_answer: str

# --- 3. BUILD THE ROBOTS (The Nodes) ---

def fetcher_node(state: GraphState):
    print("-> [FETCHER]: Searching the Pinecone Filing Cabinet...")
    question = state["question"]
    question_math = embedding_model.encode(question).tolist()
    
    answers = index.query(vector=question_math, top_k=1, include_metadata=True)
    best_doc = answers['matches'][0]['metadata']['text']
    
    return {"document": best_doc, "source": "Pinecone"}

def web_search_node(state: GraphState):
    print("-> [WEB SEARCHER]: Pinecone failed. Searching the actual Internet...")
    question = state["question"]
    docs = web_search_tool.invoke({"query": question})
    web_results = "\n".join([d["content"] for d in docs])
    
    return {"document": web_results, "source": "Tavily Web Search"}

def writer_node(state: GraphState):
    print("-> [WRITER]: Writing the final professional answer...")
    question = state["question"]
    document = state["document"]
    
    prompt = f"Answer this question: '{question}' using ONLY this context: {document}"
    response = llm.invoke(prompt)
    
    return {"final_answer": response.content}

# --- 4. THE MANAGER (The Conditional Edge) ---

def grade_document_manager(state: GraphState):
    print("-> [MANAGER]: Grading the document...")
    question = state["question"]
    document = state["document"]
    
    # We split the prompt into distinct roles to help Groq handle the tool call correctly
    messages = [
        (
            "system", 
            "You are a strict teacher grading a test. Look at the user's question and the document provided. "
            "If the document contains keywords or ideas that help answer the question, grade it 'yes'. "
            "If the document is totally off-topic, grade it 'no'. You must output your answer using the provided structured form."
        ),
        (
            "human", 
            f"Question: {question}\n\nDocument: {document}"
        )
    ]
    
    # Pass the structured messages instead of a single string
    grade = grader_robot.invoke(messages)
    
    if grade.binary_score.lower() == "yes":
        print("   [MANAGER DECISION]: Grade is YES! Sending to Writer.")
        return "generate"
    else:
        print("   [MANAGER DECISION]: Grade is NO! Sending to Web Searcher.")
        return "web_search"

# --- 5. ASSEMBLE THE GRAPH ---
workflow = StateGraph(GraphState)

# Add the robots to the map
workflow.add_node("fetch", fetcher_node)
workflow.add_node("web_search", web_search_node)
workflow.add_node("generate", writer_node)

# Set the starting point
workflow.set_entry_point("fetch")

# The Fetcher passes the clipboard to the Manager, who decides where it goes next
workflow.add_conditional_edges(
    "fetch",
    grade_document_manager,
    {
        "generate": "generate", # If 'generate', go to Writer
        "web_search": "web_search" # If 'web_search', go to Web
    }
)

# After Web Search, it always goes to the Writer
workflow.add_edge("web_search", "generate")
# After the Writer, we are done!
workflow.add_edge("generate", END)

# Compile the team!
app = workflow.compile()

# --- 6. RUN THE SIMULATION ---

# TEST 1: A question Pinecone knows (Apple's supply chain)
question_1 = "What are the risks to the supply chain?"

# TEST 2: A question Pinecone definitely DOES NOT know
question_2 = "Who won the Super Bowl in 2024?"

print("\n===========================================")
print(f"TELLING THE TEAM TO ANSWER: '{question_2}'")
print("===========================================")

# Run the graph!
final_state = app.invoke({"question": question_2})

print("\n✨ *** FINAL RESULT *** ✨")
print(f"Source Used: {final_state['source']}")
print(f"Answer: {final_state['final_answer']}")