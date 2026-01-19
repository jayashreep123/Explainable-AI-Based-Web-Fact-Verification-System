from googleapiclient.discovery import build

# Replace with your API key and Custom Search Engine ID
API_KEY = "AIzaSyCblRL-2gb-2SG9-1r6PVx-n1rAZ53xSN8"
CSE_ID = "65d2bf81239904b08"

def google_search(query):
    service = build("customsearch", "v1", developerKey=API_KEY)
    res = service.cse().list(q=query, cx=CSE_ID).execute()
    return res.get("items", [])

# Example usage
results = google_search("Python programming")
for item in results:
    print(item["title"])
    print(item["link"])