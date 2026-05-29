import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

load_dotenv()

model = ChatGroq(
    model="llama-3.1-8b-instant",
    groq_api_key=os.getenv("GROQ_API_KEY")
)

store = {}

def get_session_history(session_id: str) -> BaseChatMessageHistory:
    if session_id not in store:
        store[session_id] = ChatMessageHistory()
    return store[session_id]

# ⚠️ Updated from deprecated bare model → RunnableWithMessageHistory wrapper (latest as of 2025)
with_message_history = RunnableWithMessageHistory(model, get_session_history)

config1 = {"configurable": {"session_id": "chat1"}}

# Introduce name in session 1
with_message_history.invoke(
    [HumanMessage(content="Hi, my name is Krish and I am an AI engineer")],
    config=config1
)

# Follow-up in session 1 — model should remember the name
response = with_message_history.invoke(
    [HumanMessage(content="What's my name?")],
    config=config1
)
print(f"[chat1] {response.content}")

# New session — model has no memory of chat1
config2 = {"configurable": {"session_id": "chat2"}}
response = with_message_history.invoke(
    [HumanMessage(content="What's my name?")],
    config=config2
)
print(f"[chat2 - fresh session] {response.content}")
