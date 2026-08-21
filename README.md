# Resume/Document Q&A Chatbot using RAG

PDF/DOCX/TXT upload karke usse chat/sawal-jawab karne wala chatbot —
**LangChain** + **ChromaDB** + free **HuggingFace embeddings** + **Groq/Gemini/OpenAI LLM** + **Streamlit**.

---

## 📁 Project Structure

```
rag_chatbot_project/
├── rag_pipeline.py    # Core RAG logic: load -> chunk -> embed -> ChromaDB -> retrieve -> LLM
├── app.py              # Streamlit chat UI (main way to use this)
├── cli.py               # Optional terminal-based tester (no UI needed)
├── requirements.txt      # All dependencies
├── .env.example           # Template for API keys
└── README.md
```

---

## 1️⃣ Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### Get a free API key (only need ONE)

| Provider | Free? | Get key here |
|---|---|---|
| **Groq** (recommended — fast + free) | ✅ Yes | https://console.groq.com/keys |
| **Google Gemini** | ✅ Free tier | https://aistudio.google.com/apikey |
| **OpenAI** | ❌ Paid | https://platform.openai.com/api-keys |

Copy `.env.example` → `.env` and paste your key in:

```bash
cp .env.example .env
# then edit .env and fill in e.g. GROQ_API_KEY=gsk_xxxxxxxx
```

(Ya tum key ko seedha Streamlit sidebar me bhi paste kar sakte ho — `.env` file zaroori nahi hai.)

**Note:** Embeddings **free & local** hain (HuggingFace `all-MiniLM-L6-v2`, CPU pe chalta hai,
koi API key nahi chahiye) — sirf LLM (answer generate karne) ke liye ek key chahiye.

---

## 2️⃣ Run — Streamlit Chat UI (main way)

```bash
streamlit run app.py
```

1. Sidebar me provider choose karo (Groq recommended) aur API key daalo
2. Document upload karo (PDF/DOCX/TXT) — chunking + embedding + ChromaDB storage automatic hoga
3. Chat box me sawal poocho — har answer ke neeche **"View source chunks used"** expander hai
   jisse pata chalega answer kaunse actual document text se aaya (transparency + anti-hallucination)

---

## 3️⃣ Run — Terminal version (quick test, no UI)

```bash
python cli.py path/to/resume.pdf --provider groq
```

---

## 4️⃣ Kaise kaam karta hai (RAG pipeline)

1. **Load** — PDF/DOCX/TXT ko LangChain loaders se text me convert karte hain
2. **Chunk** — `RecursiveCharacterTextSplitter` se document ko ~1000-character overlapping
   pieces me todte hain (overlap = 150 chars, taaki context boundary pe cut na ho)
3. **Embed** — har chunk ko `sentence-transformers/all-MiniLM-L6-v2` se vector me convert
   karte hain (free, local, CPU pe chalta hai)
4. **Store** — vectors ko **ChromaDB** me local disk pe store karte hain (`chroma_db/` folder)
5. **Retrieve** — jab user sawal poochta hai, uska embedding banake ChromaDB me sabse
   similar top-k (default 4) chunks dhundte hain
6. **Generate** — retrieved chunks + question ko ek custom prompt me daal ke LLM ko bhejte hain —
   prompt explicitly kehta hai *"sirf diye gaye context se answer do, invent mat karo"*
   (ye hallucination reduce karta hai)

---

## 5️⃣ Resume Bullets (project complete hone ke baad)

> - Built a Retrieval-Augmented Generation (RAG) chatbot using LangChain and ChromaDB for document-based question answering
> - Implemented prompt engineering techniques (context-grounding, explicit "don't hallucinate" instructions) to improve response accuracy and reduce hallucinations
> - Integrated LLM APIs (Groq/Gemini/OpenAI) with vector search for context-aware conversational responses
> - Designed a Streamlit chat interface with source-citation transparency, allowing users to verify answers against original document chunks

---

## Troubleshooting

- **"Enter your API key" warning:** sidebar me key daalo ya `.env` file bana ke usme daal do.
- **First run slow:** HuggingFace embedding model (~80MB) pehli baar download hota hai, uske baad cached rehta hai.
- **Bad/irrelevant answers:** `k` (retrieved chunks) sidebar slider se badhao, ya `chunk_size`
  `rag_pipeline.py` me adjust karo (bada document ho to chunk_size thoda kam rakho).
- **ChromaDB error on re-upload:** naya document upload karne par purana `chroma_db/` folder
  automatically delete ho jata hai (`build_vectorstore` me handle hai) — agar phir bhi error aaye
  to manually `chroma_db/` folder delete karke retry karo.
- **Different file types:** currently PDF, DOCX, TXT supported hain. Isse extend karna ho
  (e.g. .csv, .pptx) to `rag_pipeline.py` ke `load_document()` function me naya loader add karo.
