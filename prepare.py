"""Extract the novel and preserve physical PDF page numbers."""
import json
import re
from pathlib import Path

URL = "https://www.planetebook.com/free-ebooks/moby-dick.pdf"


def clean(text):
    text = re.sub(r"(?<=\w)-\s*\n(?=\w)", "", text)
    text = re.sub(r"Free eBooks at (?:www\.)?Planet ?eBook\.com", "", text, flags=re.I)
    return " ".join(text.replace("\xad", "").split())


def prepare():
    import requests
    from langchain_community.document_loaders import PyPDFLoader
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    pdf = Path("novel.pdf")
    if not pdf.exists():
        response = requests.get(URL, timeout=90)
        response.raise_for_status()
        if not response.content.startswith(b"%PDF"):
            raise ValueError("Download failed. Supply novel.pdf manually.")
        pdf.write_bytes(response.content)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1800, chunk_overlap=0, separators=[". ", "? ", "! ", " ", ""]
    )
    chunks = []
    words = 0
    for page in PyPDFLoader(str(pdf)).lazy_load():
        number = page.metadata["page"] + 1
        body = clean(page.page_content)
        if number == 1 or len(body.split()) < 35:
            continue
        words += len(body.split())
        for passage in splitter.split_text(body):
            if len(passage.split()) >= 35:
                chunks.append(dict(page=number, text=passage))
    if words <= 100000:
        raise ValueError(f"Only {words} words extracted")
    Path("chunks.json").write_text(json.dumps(chunks, ensure_ascii=False))
    Path("words.txt").write_text(str(words))
    print(words, "words,", len(chunks), "passages")


if __name__ == "__main__":
    prepare()
