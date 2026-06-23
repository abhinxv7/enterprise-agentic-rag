import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

load_dotenv()

# 1. Wake up our free Llama-3 brain through LangChain
# We use LangChain here because it makes it super easy to force the AI to output specific formats
llm = ChatGroq(model="llama-3.1-8b-instant", api_key=os.environ.get("GROQ_API_KEY"))

# 2. Give the robot a strict form to fill out
# We don't want a paragraph, we ONLY want a 'yes' or 'no'
class Grade(BaseModel):
    """Binary score for relevance check."""
    binary_score: str = Field(description="Answer 'yes' if the document is relevant to the question, or 'no' if it is not.")

# 3. Give the Grader its instructions
grader_prompt = """You are a strict teacher grading a test. 
Look at the user's question and the document provided. 
If the document contains keywords or ideas that help answer the question, grade it 'yes'. 
If the document is totally off-topic, grade it 'no'.

Question: {question}

Document: {document}
"""

# 4. Create the Grader Robot
# We force the LLM to only respond using our Grade form (yes/no)
grader_robot = llm.with_structured_output(Grade)

print("The Grader Robot is ready for duty! 🤖📝")