
from pathlib import Path
import hashlib
import json

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


DOCS_FOLDER = Path("docs")
DB_FOLDER = Path("database")
TRACKER_FILE = DB_FOLDER / "indexed_files.json"

COLLECTION_NAME = "personal_knowledge"


def get_file_hash(file_path):

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:

        for block in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(block)

    return sha256.hexdigest()


def load_tracker():

    if TRACKER_FILE.exists():

        try:
            with open(TRACKER_FILE, "r", encoding="utf-8") as file:
                return json.load(file)

        except (json.JSONDecodeError, OSError):
            print("Tracker file could not be read. Starting fresh.")

    return {}


def save_tracker(tracker):

    with open(TRACKER_FILE, "w", encoding="utf-8") as file:
        json.dump(tracker, file, indent=4)


def create_embeddings():

    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={
            "normalize_embeddings": True,
            "batch_size": 8
        }
    )


def load_document(file_path):

    if file_path.suffix.lower() == ".pdf":
        loader = PyPDFLoader(str(file_path))

    elif file_path.suffix.lower() in [".txt", ".md"]:
        loader = TextLoader(
            str(file_path),
            encoding="utf-8"
        )

    else:
        return []

    return loader.load()


def main():

    DOCS_FOLDER.mkdir(exist_ok=True)
    DB_FOLDER.mkdir(exist_ok=True)

    tracker = load_tracker()

    database = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=create_embeddings(),
        persist_directory=str(DB_FOLDER)
    )

    files = [
        file for file in DOCS_FOLDER.iterdir()
        if file.is_file()
        and file.suffix.lower() in [".pdf", ".txt", ".md"]
    ]

    current_files = {file.name for file in files}

    # Remove documents that no longer exist.
    deleted_files = set(tracker.keys()) - current_files

    for filename in deleted_files:

        old_path = str(DOCS_FOLDER / filename)

        database.delete(
            where={"source": old_path}
        )

        del tracker[filename]

        print(f"Removed deleted document: {filename}")

    new_count = 0

    for file_path in files:

        print(f"\nChecking: {file_path.name}")

        file_hash = get_file_hash(file_path)

        if tracker.get(file_path.name) == file_hash:
            print("Already indexed. Skipping.")
            continue

        print("Loading document...")

        documents = load_document(file_path)

        if not documents:
            print("No readable content found.")
            continue

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=700,
            chunk_overlap=100
        )

        chunks = splitter.split_documents(documents)

        print(f"Creating {len(chunks)} chunks...")

        # Remove old chunks before indexing updated content.
        database.delete(
            where={"source": str(file_path)}
        )

        ids = []

        for index, chunk in enumerate(chunks):

            unique_text = (
                f"{file_hash}:{file_path.name}:"
                f"{index}:{chunk.page_content}"
            )

            chunk_id = hashlib.sha256(
                unique_text.encode("utf-8")
            ).hexdigest()

            ids.append(chunk_id)

        database.add_documents(
            documents=chunks,
            ids=ids
        )

        tracker[file_path.name] = file_hash
        save_tracker(tracker)

        new_count += 1

        print(f"Indexed successfully: {file_path.name}")

    save_tracker(tracker)

    print("\n-----------------------------")

    if new_count == 0:
        print("No new or modified documents found.")

    else:
        print(f"Successfully indexed {new_count} document(s).")

    print("Total chunks in database:", database._collection.count())


if __name__ == "__main__":
    main()
