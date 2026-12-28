"""Web page for the assistant. Run: streamlit run app.py"""
import time
import streamlit as st
from core import Assistant, LLM

st.title("On-device Document Assistant")
st.caption(f"Model: {LLM}. Your document and questions stay on this laptop.")

method = st.sidebar.radio("Retrieval method", ["hybrid", "bm25"])


@st.cache_resource(show_spinner="Reading the document (first time is slow)...")
def load(method):
    return Assistant("document.pdf", method)


try:
    bot = load(method)
except FileNotFoundError:
    st.error("Put your PDF in this folder and name it document.pdf")
    st.stop()

question = st.text_input("Ask a question about the document")
if question:
    start = time.time()
    with st.spinner("Thinking..."):
        answer, passages = bot.ask(question)
    st.write(answer)
    st.caption(f"{time.time() - start:.1f} seconds")
    st.subheader("Passages used")
    for p in passages:
        with st.expander(f"Page {p['page']}"):
            st.write(p["text"])
