import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_core.messages.utils import trim_messages

load_dotenv()

model = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.7,
    groq_api_key=os.getenv("GROQ_API_KEY")
)

messages = [
    SystemMessage(content="You are a good assistant."),
    HumanMessage(content="Hi, I am Bob"),
    AIMessage(content="Hi!"),
    HumanMessage(content="I like vanilla ice cream"),
    AIMessage(content="Nice"),
    HumanMessage(content="What is 2 + 2?"),
    AIMessage(content="4"),
    HumanMessage(content="Thanks"),
    AIMessage(content="You're welcome!"),
]

# Keeps only the most recent messages that fit within max_tokens,
# always preserving the system message and starting on a human turn
trimmer = trim_messages(
    max_tokens=30,
    strategy="last",
    token_counter=model,
    include_system=True,
    allow_partial=False,
    start_on="human"
)

trimmed = trimmer.invoke(messages)

print(f"Original: {len(messages)} messages → Trimmed: {len(trimmed)} messages\n")
for msg in trimmed:
    print(f"{msg.__class__.__name__}: {msg.content}")
