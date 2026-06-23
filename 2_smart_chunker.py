import os
from dotenv import load_dotenv
from llama_parse import LlamaParse
import nest_asyncio

# This is a little trick to make async code work nicely in some environments
nest_asyncio.apply()

# Load the secret API key from our .env file
load_dotenv()

# 1. Set up the Smart Chopper
# We tell it to turn the document into "markdown", which is great for keeping tables neat!
parser = LlamaParse(
    api_key=os.environ.get("LLAMA_CLOUD_API_KEY"),
    result_type="markdown",
    verbose=True
)

# 2. Find the file we just downloaded (you may need to adjust this path based on what downloaded)
# The downloader usually saves it in sec-edgar-filings/AAPL/10-K/...
# Replace 'path_to_file' with the actual path in your VS Code explorer
file_path = "clean_apple_report.html" 

print(f"Reading and smart-chopping the document: {file_path}")

# 3. Chop it up!
parsed_documents = parser.load_data(file_path)

# 4. Save the beautiful, clean text to a new file so we can look at it
with open("clean_apple_10k.md", "w", encoding="utf-8") as f:
    f.write(parsed_documents[0].text)

print("Done! Open clean_apple_10k.md to see the magic.")