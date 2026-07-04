import streamlit as st
from rag_engine import process_pdfs, answer_question

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(
    page_title="🤖 Multi PDF RAG Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -----------------------------
# SESSION STATE
# -----------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

if "processed" not in st.session_state:
    st.session_state.processed = False

# -----------------------------
# CUSTOM CSS
# -----------------------------
st.markdown("""
<style>

#MainMenu {visibility:hidden;}
footer {visibility:hidden;}
header {visibility:hidden;}

.stApp{
    background: linear-gradient(135deg,#EEF7FF,#FFFFFF,#F3FFF7);
}

.block-container{
    padding-top:1rem;
}

.title{
    text-align:center;
    font-size:42px;
    font-weight:bold;
    color:#1565C0;
}

.subtitle{
    text-align:center;
    color:gray;
    margin-bottom:20px;
}

.chat-container{
    background:white;
    padding:15px;
    border-radius:15px;
}

div.stButton > button{
    width:100%;
    height:50px;
    border-radius:10px;
    background:#1976D2;
    color:white;
    font-size:17px;
    border:none;
}

div.stButton > button:hover{
    background:#0D47A1;
    color:white;
}

.upload-box{
    background:white;
    border-radius:15px;
    padding:10px;
}

</style>
""", unsafe_allow_html=True)

# -----------------------------
# SIDEBAR
# -----------------------------

with st.sidebar:

    st.title("📂 PDF Manager")

    uploaded_files = st.file_uploader(
        "Upload PDF Files",
        type="pdf",
        accept_multiple_files=True
    )

    st.divider()

    st.subheader("Uploaded PDFs")

    if uploaded_files:

        for pdf in uploaded_files:

            st.write("📄", pdf.name)

    else:

        st.info("No PDFs Uploaded")

    st.divider()

    process_button = st.button(
        "🚀 Process PDFs",
        use_container_width=True
    )

    clear_button = st.button(
        "🗑 Clear Chat",
        use_container_width=True
    )

# -----------------------------
# MAIN PAGE
# -----------------------------

st.markdown(
"""
<div class="title">
🤖 Multi PDF RAG Assistant
</div>
""",
unsafe_allow_html=True
)

st.markdown(
"""
<div class="subtitle">
Chat with Multiple PDFs using Llama 3 + ChromaDB
</div>
""",
unsafe_allow_html=True
)

st.divider()
# -------------------------------------------------------
# PROCESS PDFS
# -------------------------------------------------------

if process_button:

    if uploaded_files:

        with st.spinner("📚 Processing PDFs..."):

            process_pdfs(uploaded_files)

        st.session_state.processed = True

    else:

        st.warning("Please upload at least one PDF.")

# -------------------------------------------------------
# SHOW CHAT HISTORY
# -------------------------------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

# -------------------------------------------------------
# CHAT SECTION
# -------------------------------------------------------

if st.session_state.processed:

    st.markdown("### 💬 Chat")

    question = st.chat_input(
        "Ask anything about your uploaded PDFs..."
    )

    if question:

        # Save User Question
        st.session_state.messages.append(
            {
                "role": "user",
                "content": question
            }
        )

        with st.chat_message("user"):

            st.markdown(question)

        # Generate Answer
        with st.chat_message("assistant"):

            with st.spinner("🤖 Thinking..."):

                answer = answer_question(question)

                st.markdown(answer)

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer
            }
        )

else:

    st.info(
        "👈 Upload one or more PDFs and click **Process PDFs** to start chatting."
    )

# -------------------------------------------------------
# SIDEBAR INFORMATION
# -------------------------------------------------------

with st.sidebar:

    st.divider()

    st.subheader("📊 Status")

    if st.session_state.processed:

        st.success("Ready to answer questions")

    else:

        st.warning("PDFs not processed")

    st.divider()

    st.caption("Powered by Llama 3 + ChromaDB")

