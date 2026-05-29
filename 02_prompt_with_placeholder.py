import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

load_dotenv()

model = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.7,
    groq_api_key=os.getenv("GROQ_API_KEY")
)

# ⚠️ Updated from deprecated bare model wrapping → prompt+model chain with MessagesPlaceholder (latest as of 2025)
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. Answer all questions in {language}."),
    MessagesPlaceholder(variable_name="messages")
])

chain = prompt | model

store = {}

def get_session_history(session_id: str) -> BaseChatMessageHistory:
    if session_id not in store:
        store[session_id] = ChatMessageHistory()
    return store[session_id]

with_message_history = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key="messages"
)

config = {"configurable": {"session_id": "chat4"}}

with_message_history.invoke(
    {"messages": [HumanMessage(content="Hi, I am Krish")], "language": "Hindi"},
    config=config
)

response = with_message_history.invoke(
    {"messages": [HumanMessage(content="What's my name?")], "language": "Hindi"},
    config=config
)
print(response.content)
