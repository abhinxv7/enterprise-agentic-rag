# 1.5_clean_edgar_data.py

# Replace this with the actual path to your downloaded .txt file
messy_file_path = "sec-edgar-filings/AAPL/10-K/0000320193-25-000079/full-submission.txt" 

print("Opening the messy government file...")
with open(messy_file_path, "r", encoding="utf-8") as f:
    content = f.read()

# The actual readable report is always hidden between the first <DOCUMENT> and </DOCUMENT> tags
start_tag = "<DOCUMENT>"
end_tag = "</DOCUMENT>"

start_idx = content.find(start_tag)
end_idx = content.find(end_tag, start_idx)

if start_idx != -1 and end_idx != -1:
    # Cut out the clean HTML
    clean_html = content[start_idx + len(start_tag):end_idx]
    
    # Save it as a new HTML file in your main folder
    with open("clean_apple_report.html", "w", encoding="utf-8") as f:
        f.write(clean_html)
    print("Success! We extracted the clean HTML report.")
else:
    print("Uh oh, couldn't find the document tags.")