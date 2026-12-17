
import os
from pathlib import Path
from functools import lru_cache

from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

from memory import add_exchange, get_memory

load_dotenv()

DB_FOLDER = "database"
COLLECTION_NAME = "personal_knowledge"


@lru_cache(maxsize=1)
def get_embeddings():

    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )


@lru_cache(maxsize=1)
def get_database():

    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=DB_FOLDER
    )


@lru_cache(maxsize=1)
def get_llm():

    api_key = os.getenv("GOOGLE_API_KEY")

    if not api_key:
        raise ValueError("Google API key not found in .env")

    return ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=api_key
    )




def retrieve_context(question, selected_document=None):

    database = get_database()

    search_filter = None

    if selected_document and selected_document != "All documents":
        search_filter = {
            "source": str(Path("docs") / selected_document)
        }

    # Retrieve a broader set of candidate chunks
    results = database.max_marginal_relevance_search(
        query=question,
        k=5,
        fetch_k=20,
        lambda_mult=0.7,
        filter=search_filter
    )

    context_parts = []
    sources = []
    seen_sources = set()

    for document in results:

        source = document.metadata.get("source", "Unknown")
        page_index = document.metadata.get("page", "Unknown")

        page = (
            page_index + 1
            if isinstance(page_index, int)
            else page_index
        )

        context_parts.append(
            f"""
Source: {source}
Page: {page}

Content:
{document.page_content}
"""
        )

        source_key = (source, page)

        if source_key not in seen_sources:

            seen_sources.add(source_key)

            sources.append({
                "source": source,
                "page": page,
                "excerpt": document.page_content
            })

    context = "\n\n".join(context_parts)

    return context, sources



def generate_answer_with_sources(question, selected_document=None):

    llm = get_llm()

    context, sources = retrieve_context(
        question,
        selected_document
    )

    if not context:

        answer = (
            "I couldn't find relevant information in "
            "the selected document. Try another question "
            "or select a different document."
        )

        add_exchange(question, answer)

        return {
            "answer": answer,
            "sources": []
        }

    history = get_memory()
    conversation_history = ""

    for exchange in history[-5:]:

        conversation_history += f"""
User: {exchange['user']}
Assistant: {exchange['assistant']}
"""

    prompt = ChatPromptTemplate.from_template("""
You are a helpful personal document assistant.

Use ONLY the document context below as factual evidence.

Rules:
1. Do not invent information.
2. If the context does not answer the question, say so.
3. Keep answers clear and well organized.
4. Never invent filenames or page numbers.
5. The application displays retrieved sources separately.
6. Do not use unrelated information from conversation history
   as evidence.

Previous conversation:
{history}

Document context:
{context}

Current question:
{question}

Answer:
""")

    chain = prompt | llm

    response = chain.invoke({
        "history": conversation_history,
        "context": context,
        "question": question
    })

    if isinstance(response.content, list):

        answer = "\n".join(
            item["text"]
            for item in response.content
            if isinstance(item, dict)
            and item.get("type") == "text"
        )

    else:
        answer = response.content

    add_exchange(question, answer)

    return {
        "answer": answer,
        "sources": sources
    }


def generate_answer(question):

    result = generate_answer_with_sources(question)

    return result["answer"]
