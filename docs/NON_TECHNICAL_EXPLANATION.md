# How DocuMind Works — Plain-English Guide & UML Sequence Models

This guide breaks DocuMind down into **two simple stories** so you can explain it clearly to anyone—recruiters, product managers, executives, or non-technical friends.

**Visual UML Sequence File (draw.io):** [documind_sequence_nontechnical.drawio](file:///C:/Users/arya0/.gemini/antigravity-ide/scratch/documind/docs/documind_sequence_nontechnical.drawio) *(contains 2 tabs: `1. Uploading a Document` and `2. Asking a Question`)*.

---

## The 30-Second Elevator Pitch

> *"Normal AI chatbots guess answers from memory and sometimes make things up. DocuMind works like a careful research assistant in a library: you hand it your PDFs or Word docs once, it files every paragraph by meaning, and whenever you ask a question, it pulls the exact relevant pages first and tells the AI to answer **only** from those pages—complete with clickable `[1]`, `[2]` footnotes showing the document name and page number."*

---

## Meet the 5 Characters (Non-Technical vs. Technical Mapping)

| Character in the Story | Plain-English Role | Actual Component in DocuMind |
| :--- | :--- | :--- |
| **You (User)** | Uploads files & asks questions | User in browser |
| **Web App Screen** | The front desk where you interact | Streamlit UI (`frontend/app.py`, `document_manager.py`, `chat_interface.py`) |
| **DocuMind Brain** | The coordinator that orchestrates every step | FastAPI Backend + Pipeline (`app/main.py`, `routes_*.py`, `app/core/pipeline.py`) |
| **Memory & Filing** | Stores original files, paragraphs, search index, and chat history | `data/uploads/`, SQLite (`data/documind.db`), ChromaDB (`data/chroma_db/`) |
| **Google Gemini AI** | Translates text into "meaning fingerprints" and writes cited answers | Google Gemini API (`gemini-embedding-001` & `gemini-3.6-flash`) |

---

## Part 1: Teaching DocuMind (Uploading a Document)

When you upload a PDF, Word doc, TXT, or Markdown file, DocuMind does the heavy reading **once** so future questions are fast.

```mermaid
sequenceDiagram
    actor User as You (User)
    participant UI as Web App Screen
    participant Brain as DocuMind Brain
    participant AI as Google Gemini AI
    participant Mem as Memory & Filing

    User->>UI: 1. Pick & upload a file (PDF, Word, TXT, MD)
    UI->>Brain: 2. Send file to backend
    Brain->>Brain: 3. Read pages & split into bite-sized paragraphs
    Brain->>AI: 4. Turn paragraphs into "meaning fingerprints"
    AI-->>Brain: 5. Return meaning fingerprints
    Brain->>Mem: 6. Save original file, paragraphs & fingerprints
    Mem-->>Brain: 7. Confirm saved & indexed
    Brain-->>UI: 8. Send page & paragraph count
    UI-->>User: 9. Show green READY badge
```

### How to say this out loud:
1. *"First, I drop a file into the sidebar."*
2. *"DocuMind reads every page and cuts the text into small, overlapping paragraphs—like making index cards so no sentence gets cut in half."*
3. *"Next, it asks Gemini to turn each paragraph into a numerical 'meaning fingerprint' (so searching later understands concepts, not just exact words)."*
4. *"Everything gets stored in our local filing cabinet, and the card turns green **READY**."*

---

## Part 2: Asking a Question (Getting a Cited Answer)

When you ask a question, DocuMind **never** asks the AI to guess from memory. It finds the evidence first, then writes the answer.

```mermaid
sequenceDiagram
    actor User as You (User)
    participant UI as Web App Screen
    participant Brain as DocuMind Brain
    participant Mem as Memory & Filing
    participant AI as Google Gemini AI

    User->>UI: 1. Ask a question in chat
    UI->>Brain: 2. Request live streaming answer
    Brain->>Mem: 3. Check last 3 turns of chat history
    Mem-->>Brain: Return recent context
    Brain->>AI: 4. Turn question into a "meaning fingerprint"
    AI-->>Brain: Return question fingerprint
    Brain->>Mem: 5. Find top matching document paragraphs

    opt Coming in Phase 3: Extra Smart Filtering
        Note over Brain,Mem: Combine Meaning Search + Exact Word Search (BM25)<br/>+ Local Relevance Judge (Top 20 narrowed to Top 5)
    end

    Mem-->>Brain: 6. Return best paragraphs + page numbers
    Brain-->>UI: 7. Send matching source cards FIRST ([1], [2])
    Brain->>AI: 8. "Answer ONLY using these pages & cite [1][2]"

    loop Live Typing Effect
        AI-->>Brain: 9a. Stream words as they are written
        Brain-->>UI: 9b. Forward words live
        UI-->>User: 9c. Display answer word-by-word
    end

    Brain->>Mem: 10. Save Q&A + sources to chat history
    User->>UI: 11. Click "Sources" to verify exact quote & page
```

### How to say this out loud:
1. *"When you ask a question, DocuMind remembers the last couple of messages so follow-up questions feel natural."*
2. *"It converts your question into the same kind of 'meaning fingerprint' and searches the filing cabinet for the most relevant paragraphs."*
3. *"*(In our next upgrade—Phase 3—it will combine meaning search, exact keyword search, and a local relevance judge to narrow 20 candidates down to the sharpest 5.)*"*
4. *"Before writing a single word, DocuMind locks down the exact sources (`[1]`, `[2]`), hands ONLY those paragraphs to Gemini, and instructs it: 'Don't make anything up—cite every fact.'"*
5. *"The answer types out live on screen, and you can expand the **Sources** box underneath to read the exact quote and page number."*
