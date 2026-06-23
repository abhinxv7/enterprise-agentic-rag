from sec_edgar_downloader import Downloader

# 1. Set up the downloader. 
# The government requires a name and email so they know who is downloading.
dl = Downloader("EnterpriseRAG", "your.email@example.com")

# 2. Tell it to fetch the latest 10-K report for Apple
print("Downloading Apple's latest 10-K report...")
dl.get("10-K", "AAPL", limit=1)

print("Download complete! Check your VS Code file explorer.")