# LangChain Chatbot with Memory

Four standalone scripts that each demonstrate a progressively more complete approach to managing conversation history in LangChain. Run them in order to see how each builds on the last.

| Script | What It Shows |
|---|---|
| `01_basic_memory.py` | `RunnableWithMessageHistory` wrapping a bare LLM — per-session memory in a dict |
| `02_prompt_with_placeholder.py` | `MessagesPlaceholder` in a prompt template — adds a language parameter to the system message |
| `03_token_trimming.py` | `trim_messages` — keeps only the most recent messages that fit within a token budget |
| `04_trimmer_with_chain.py` | Combines trimming + prompt + model into one LCEL chain with full session history |

---

## Setup

```bash
git clone https://github.com/imbhaskarm/langchain-chatbot-with-memory.git
cd langchain-chatbot-with-memory
python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
```

Add your Groq API key to `.env`. Get a free key at https://console.groq.com

---

## Run

Each script is independent:

```bash
python 01_basic_memory.py
python 02_prompt_with_placeholder.py
python 03_token_trimming.py
python 04_trimmer_with_chain.py
```

---

## What I Learned

- LangChain stores session history in a plain Python dict keyed by `session_id` — no database needed for simple use cases
- `MessagesPlaceholder` is the right way to inject conversation history into a prompt template; inserting messages manually breaks the chain
- `trim_messages` with `strategy="last"` + `start_on="human"` ensures the trimmed window always ends with the most recent exchange and starts cleanly on a human message
- Wrapping `itemgetter("messages") | trimmer` inside `RunnablePassthrough.assign` makes trimming a composable step inside the chain rather than a pre-processing side effect

---

## Tech Stack

| Tool | Purpose |
|---|---|
| LangChain | Chain composition, message history, token trimming |
| Groq (Llama 3.1 8B) | LLM inference |
| python-dotenv | Environment variable loading |

---

## GitHub Topics

`langchain` `groq` `chatbot` `memory` `python`
