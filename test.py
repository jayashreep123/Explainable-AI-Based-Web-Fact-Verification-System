from googleapiclient.discovery import build

# Replace with your API key and Custom Search Engine ID
API_KEY = ""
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
