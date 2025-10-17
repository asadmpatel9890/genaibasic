import streamlit as st
from langchain_groq import ChatGroq  # or use ChatOpenAI if you prefer
from agent.rag_chain import RagService
from agent.memory import ShortMemory
from dotenv import load_dotenv
import os

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")


st.set_page_config(page_title="FAQ Chatbot", page_icon="💬")
st.title("💬 ShopGenie FAQ Assistant")

# Initialize session state
if "memory" not in st.session_state:
    st.session_state.memory = ShortMemory()
if "agent" not in st.session_state:
    llm = ChatGroq(groq_api_key=api_key,temperature=0.3, model_name="openai/gpt-oss-20b")
    rag = RagService().make_chain(llm)
    st.session_state.agent = rag

# Display conversation history
for role, text in st.session_state.memory.buf:
    with st.chat_message(role):
        st.markdown(text)

# Chat input
user_input = st.chat_input("Ask me anything about ShopGenie orders, returns, or shipping!")

if user_input:
    st.session_state.memory.add("user", user_input)
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = st.session_state.agent.invoke(user_input)
            st.markdown(response)
            st.session_state.memory.add("assistant", response)
