
import subprocess
import sys
import base64
import streamlit as st

from pathlib import Path

from rag import generate_answer_with_sources, get_database
from memory import get_memory, clear_memory


# PAGE CONFIGURATION

st.set_page_config(
    page_title="MindVault AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# CUSTOM CSS

st.markdown("""
<style>
.stApp {
    background-color: #0e1117;
    color: #f1f5f9;
}

[data-testid="stSidebar"] {
    background-color: #151923;
    border-right: 1px solid #262d3a;
}

.main-title {
    font-size: 32px;
    font-weight: 700;
    color: #f1f5f9;
}

.subtitle {
    color: #929bad;
    font-size: 14px;
    margin-bottom: 25px;
}

.stButton > button {
    border-radius: 10px;
    background-color: #202735;
    color: #f1f5f9;
    border: 1px solid #303849;
    min-height: 42px;
}

.stButton > button:hover {
    border-color: #8b9cf7;
    color: #a5b4fc;
}
</style>
""", unsafe_allow_html=True)


# FOLDER CONFIGURATION

BASE_FOLDER = Path(__file__).parent
DOCS_FOLDER = BASE_FOLDER / "docs"
DOCS_FOLDER.mkdir(exist_ok=True)


# GET AVAILABLE DOCUMENTS

def get_document_names():

    return sorted([
        file.name
        for file in DOCS_FOLDER.iterdir()
        if file.is_file()
        and file.suffix.lower() in [".pdf", ".txt", ".md"]
    ])


# INITIALIZE UPLOADER VERSION

if "uploader_version" not in st.session_state:
    st.session_state.uploader_version = 0


# SAVE UPLOADED DOCUMENTS

def save_uploaded_documents():

    uploader_key = (
        f"document_uploader_{st.session_state.uploader_version}"
    )

    uploaded_files = st.session_state.get(
        uploader_key, []
    )

    if not uploaded_files:

        st.session_state["save_status"] = "empty"
        return

    saved_count = 0

    try:

        for uploaded_file in uploaded_files:

            file_path = DOCS_FOLDER / Path(
                uploaded_file.name
            ).name

            with open(file_path, "wb") as file:

                file.write(uploaded_file.getbuffer())

            saved_count += 1

        st.session_state["save_status"] = (
            f"{saved_count} document(s) saved successfully!"
        )

        # Change uploader key to reset the upload box
        st.session_state.uploader_version += 1

    except Exception as error:

        st.session_state["save_status"] = None
        st.session_state["save_error"] = str(error)


# DISPLAY SOURCES

def display_sources(sources):

    if not sources:

        st.caption("No source documents were retrieved.")
        return

    st.markdown("#### 📚 Sources used")

    for source in sources:

        source_path = Path(source["source"])
        page = source["page"]

        if not source_path.is_absolute():

            source_path = BASE_FOLDER / source_path

        if not source_path.exists():

            source_path = DOCS_FOLDER / Path(
                source["source"]
            ).name

        filename = Path(source["source"]).name

        with st.expander(
            f"📄 {filename} — Page {page}"
        ):

            st.caption(f"PDF Page: {page}")

            if (
                source_path.exists()
                and source_path.suffix.lower() == ".pdf"
            ):

                try:

                    pdf_bytes = source_path.read_bytes()

                    pdf_url = f"data:application/pdf;base64,{base64.b64encode(pdf_bytes).decode('utf-8')}#page={page}"
                    st.iframe(
                        pdf_url,
                        height=620,
                        scrolling=True
                        )

                except Exception as error:

                    st.error(
                        f"Could not display PDF: {error}"
                    )

            else:

                st.info(
                    "PDF preview is unavailable for this file."
                )

            st.markdown("**Retrieved passage:**")
            st.write(source["excerpt"])


# INITIALIZE CHAT HISTORY

if "messages" not in st.session_state:

    history = get_memory()

    st.session_state.messages = []

    for exchange in history:

        st.session_state.messages.append({
            "role": "user",
            "content": exchange["user"]
        })

        st.session_state.messages.append({
            "role": "assistant",
            "content": exchange["assistant"],
            "sources": []
        })


# SIDEBAR

with st.sidebar:

    st.markdown("## 🧠 MindVault AI")
    st.caption("Your personal knowledge assistant")

    st.divider()

    # NEW CONVERSATION

    if st.button(
        "＋ New Conversation",
        use_container_width=True
    ):

        clear_memory()
        st.session_state.messages = []
        st.rerun()

    st.divider()

    # SEARCH SETTINGS

    st.markdown("### 🔎 Search Settings")

    document_names = get_document_names()

    selected_document = st.selectbox(
        "Search in which document?",
        options=["All documents"] + document_names,
        key="document_selector"
    )

    st.caption(
        "Choose one document or search across your entire knowledge base."
    )

    st.divider()

    # KNOWLEDGE BASE

    st.markdown("### 📚 Knowledge Base")

    uploader_key = (
        f"document_uploader_{st.session_state.uploader_version}"
    )

    st.file_uploader(
        "Upload your documents",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
        key=uploader_key
    )

    # SAVE DOCUMENTS BUTTON

    st.button(
        "Save Documents",
        use_container_width=True,
        on_click=save_uploaded_documents
    )

    # SAVE STATUS

    if st.session_state.get("save_status") == "empty":

        st.warning("Select documents first.")

    elif st.session_state.get("save_status"):

        st.success(
            st.session_state["save_status"]
        )

    if st.session_state.get("save_error"):

        st.error(
            st.session_state["save_error"]
        )

        del st.session_state["save_error"]

    st.divider()

    # INDEX DOCUMENTS

    if st.button(
        "🔄 Index Documents",
        use_container_width=True
    ):

        with st.spinner("Indexing documents..."):

            result = subprocess.run(
                [sys.executable, "ingest.py"],
                capture_output=True,
                text=True,
                cwd=BASE_FOLDER
            )

            if result.returncode == 0:

                get_database.cache_clear()

                st.success("Knowledge base updated!")

                with st.expander("Indexing details"):

                    st.code(result.stdout)

            else:

                st.error("Indexing failed!")

                with st.expander("Error details"):

                    st.code(result.stderr)

    st.divider()

    # YOUR DOCUMENTS

    st.markdown("### 📄 Your Documents")

    documents = get_document_names()

    if documents:

        for document in documents:

            st.write(f"📄 {document}")

    else:

        st.caption("No documents uploaded yet.")

    st.divider()

    # CLEAR CONVERSATION

    if st.button(
        "🗑️ Clear Conversation",
        use_container_width=True
    ):

        clear_memory()
        st.session_state.messages = []
        st.rerun()

    st.divider()

    st.caption("Gemini + ChromaDB + HuggingFace")


# MAIN CHAT AREA

st.markdown(
    '<div class="main-title">Your Knowledge, Connected.</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Ask questions. Explore your documents. Discover insights.'
    '</div>',
    unsafe_allow_html=True
)


# WELCOME SCREEN

if not st.session_state.messages:

    st.markdown("### 👋 Welcome to MindVault")

    st.write(
        "Your documents are your knowledge base. "
        "Ask anything and let AI find the answers."
    )

    col1, col2 = st.columns(2)

    with col1:

        st.info(
            "**📖 Understand documents**\n\n"
            "Summarize concepts and find important information."
        )

    with col2:

        st.info(
            "**🔍 Search your knowledge**\n\n"
            "Get answers with source references."
        )


# DISPLAY CHAT HISTORY

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant":

            display_sources(
                message.get("sources", [])
            )


# CHAT INPUT

question = st.chat_input(
    "Ask your documents anything..."
)


# GENERATE ANSWER

if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):

        st.markdown(question)

    with st.chat_message("assistant"):

        with st.spinner(
            "Searching your knowledge base..."
        ):

            try:

                document_filter = (
                    None
                    if selected_document == "All documents"
                    else selected_document
                )

                result = generate_answer_with_sources(
                    question,
                    document_filter
                )

                answer = result["answer"]
                sources = result["sources"]

                st.markdown(answer)

                display_sources(sources)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })

            except Exception as error:

                st.error(
                    f"Something went wrong: {error}"
                )
