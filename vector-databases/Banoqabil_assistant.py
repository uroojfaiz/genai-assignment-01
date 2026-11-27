
import requests
import json
from bs4 import BeautifulSoup
from pathlib import Path
from datetime import datetime, timezone

# Official BanoQabil website pages
URLS = [
    "https://banoqabil.pk/",
    "https://banoqabil.pk/about",
    "https://banoqabil.pk/courses",
    "https://banoqabil.pk/faq",
    "https://banoqabil.pk/students",
]

headers = {
    "User-Agent": "Mozilla/5.0 (compatible; BanoQabilStudentAssistant/1.0)"
}

all_data = []

for url in URLS:
    print(f"\nCollecting: {url}")

    try:
        response = requests.get(
            url,
            headers=headers,
            timeout=25
        )
        response.raise_for_status()

        soup = BeautifulSoup(response.text, "html.parser")

        # Remove unnecessary elements
        for tag in soup([
            "script", "style", "nav",
            "footer", "header", "noscript"
        ]):
            tag.decompose()

        # Extract page content
        main = soup.find("main") or soup.find("body")

        if main is None:
            print("No page content found.")
            continue

        title = soup.title.get_text(
            strip=True
        ) if soup.title else url

        text = main.get_text(
            separator="\n",
            strip=True
        )

        if not text:
            print("No text extracted.")
            continue

        page_data = {
            "url": url,
            "title": title,
            "content": text,
            "collected_at": datetime.now(
                timezone.utc
            ).isoformat()
        }

        all_data.append(page_data)

        print("Successfully collected!")
        print("Characters:", len(text))

    except requests.RequestException as error:
        print("Could not collect this page:", error)

# Save extracted data
output_file = Path(__file__).parent / "banoqabil_data.json"

with open(output_file, "w", encoding="utf-8") as file:
    json.dump(
        all_data,
        file,
        ensure_ascii=False,
        indent=4
    )

print("\n------------------------------")
print("Website Data Collection Done!")
print("Pages collected:", len(all_data))
print("Saved file:", output_file)
