from bs4 import BeautifulSoup

print("Warming up the home-made chopper...")

# 1. Open the HTML file we rescued earlier
with open("clean_apple_report.html", "r", encoding="utf-8") as f:
    html_content = f.read()

# 2. Feed it to BeautifulSoup
print("Chopping away all the messy computer code...")
soup = BeautifulSoup(html_content, "html.parser")

# 3. Magically pull out ONLY the human-readable text!
# We tell it to put a double space ("\n\n") between paragraphs to keep it neat.
clean_text = soup.get_text(separator="\n\n", strip=True)

# 4. Save our giant masterpiece
with open("super_clean_apple_10k.txt", "w", encoding="utf-8") as f:
    f.write(clean_text)

print("Chop complete! Open super_clean_apple_10k.txt to see the whole giant report!")