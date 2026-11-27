# Lab 05 - Retrieval-Augmented Generation (RAG) Pipeline

## Laboratory Session

**Lab Number:** 05  
**Title:** Retrieval-Augmented Generation (RAG) Pipeline  
**Topic:** Embeddings, Vector Databases and RAG  
**Tools:** Python, Ollama, LangChain, ChromaDB, PyMuPDF, Streamlit

## Objective

The objective of this lab is to build a RAG system that can answer questions using my own documents. Instead of relying only on what the LLM already knows, the system first searches the documents for the most relevant parts and then gives them to the LLM, so the answer is based on real information and the sources can be shown. I built it as a **University AI Assistant** that runs fully on my own laptop using local models.

## How RAG Works in My Project

1. **Load** - `ingest.py` reads each PDF page by page and keeps the file name and page number.
2. **Split** - The text is cut into small overlapping chunks (700 characters with 120 overlap).
3. **Embed** - Each chunk is turned into a vector using the `qwen3-embedding:0.6b` model in Ollama.
4. **Store** - The vectors are saved in **ChromaDB** (`chroma_db` folder).
5. **Retrieve** - When I ask a question, the question is also turned into a vector and the 6 most similar chunks are found.
6. **Generate** - The 6 chunks and the question are sent to `llama3.2:3b`, which is told to answer **only** from these chunks and to say when the answer is not there.
7. **Show sources** - The answer is shown together with the file name and page number of the chunks that were used.

## Models and Settings

All the settings are in [config.py](config.py), so they are easy to change in one place.

| Setting | Value | Why |
|---------|-------|-----|
| Embedding model | `qwen3-embedding:0.6b` (Ollama) | Small (639 MB) and good for search. Runs locally. |
| Chat model | `llama3.2:3b` (Ollama) | Small enough (2.0 GB) to run on my laptop without a GPU. |
| Vector database | ChromaDB | Simple to use and saves the vectors on disk. |
| Chunk size | 700 characters | Gave the best results in my test (see Observations). |
| Chunk overlap | 120 characters | So a sentence is not lost when it is cut between two chunks. |
| Top K | 6 chunks | Enough context for the LLM without making the prompt too long. |
| Temperature | 0 | So the model gives the same answer every time and does not get "creative". |
| Query instruction | "Instruct: Given a question, retrieve passages..." | Qwen3-Embedding works better when the question has a short instruction in front of it. Only questions get it, not the documents. |

## Documents Used

| Document | How it was added | Chunks |
|----------|------------------|--------|
| *Attention Is All You Need* (Vaswani et al., 2017) | Placed in `data/` and loaded with `ingest.py` | 61 |
| Lab sheet 4 (Fine-tuning lab) | Uploaded through the Streamlit app | 3 |
| PUSL3205 Assessment Brief | Uploaded through the Streamlit app | 54 |
| **Total** | | **118** |

I used the Transformer paper because I already studied it in Lab 03, so I could easily check if the answers were correct. The lab sheet and assessment brief were used to test the system on real university documents.

## Project Files

| File | What it does |
|------|--------------|
| [config.py](config.py) | All the settings (models, folders, chunk size, top K) |
| [ingest.py](ingest.py) | Loads the PDFs, splits them into chunks, creates embeddings and stores them in ChromaDB |
| [rag_pipeline.py](rag_pipeline.py) | Retrieves the relevant chunks and asks the LLM. Can also be run in the terminal to ask questions |
| [app.py](app.py) | Streamlit web app with a chat window, PDF upload and a list of loaded documents |
| [requirements.txt](requirements.txt) | Python libraries needed |
| [data/](data/) | PDF documents (uploaded PDFs are saved in `data/uploads/`) |
| [screenshots/](screenshots/) | Evidence of the setup and results |

A few things I added to make the system more useful:

- **Sources with page numbers** for every answer, so the user can check where the answer came from.
- **Chunk IDs** made from the file name, page number and chunk position. If the same PDF is added again, its chunks are updated instead of being stored twice.
- **PDF upload** in the app, so new documents can be added without running `ingest.py` again.
- A strict prompt that tells the model to say it **could not find** the answer instead of making one up.

## How to Run

1. Install [Ollama](https://ollama.com) and download the two models:
   ```
   ollama pull qwen3-embedding:0.6b
   ollama pull llama3.2:3b
   ```
2. Create a virtual environment and install the libraries:
   ```
   python -m venv rag_env
   .\rag_env\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
3. Put PDF files in the `data` folder and create the vector database:
   ```
   python ingest.py
   ```
4. Ask questions in the terminal:
   ```
   python rag_pipeline.py
   ```
5. Or start the web app:
   ```
   streamlit run app.py
   ```

## Results and Evidence

**Ollama models installed**

![Ollama List](screenshots/ollama_list.png)

**ChromaDB installed in the virtual environment**

![ChromaDB Check](screenshots/chromadb_check.png)

**Ingesting the Transformer paper (11 pages, 61 chunks, 118 chunks in total after the uploads)**

![Ingest](screenshots/ingest.png)

**Asking questions in the terminal**

![RAG Pipeline](screenshots/rag_pipeline.png)

**Question that is not in the documents**

![Not Found](screenshots/rag_not_found.png)

**Streamlit chat window with sources**

![Chat Window](screenshots/chat_window.png)

**Uploading new PDFs in the app** (taken before the chunk size fix, so the answer here is still "could not find" - see Observations)

![Upload PDFs](screenshots/upload_pdfs.png)

**Answering from the uploaded documents**

![After Upload](screenshots/after_upload.png)

**Summary of test questions**

| Question | Answer | Correct? |
|----------|--------|----------|
| What does the Transformer replace? | Recurrent layers in encoder-decoder architectures | ✅ |
| How many attention heads does the Transformer use? | 8 parallel attention layers (heads) | ✅ |
| How long did the base model train? | 12 hours, 100,000 steps | ✅ |
| What BLEU score did the model get on English-to-German? | 27.3 | ⚠️ Partly - 27.3 is the base model, the big model got 28.4 |
| What is the minimum number of Q&A pairs for the fine-tuning lab? | 30 (after changing the chunk size) | ✅ |
| What is the canteen menu? | Could not find it in the documents | ✅ (correctly said no) |

## Observations

- **RAG answered correctly from the documents and showed the sources.** For questions like the number of attention heads and the training time, the answers matched the paper exactly, and the sources showed the right pages.
- **The model did not make up answers.** When I asked about the canteen menu, which is not in any document, it said it could not find it. This is very different from Lab 04, where the fine-tuned model confidently made up answers. Because of the strict prompt, RAG is much safer for factual questions.
- **Chunk size made a big difference.** At first, with a chunk size of 1000, the system could not answer *"What is the minimum number of question-answer pairs needed for the fine-tuning lab?"* even though Lab sheet 4 clearly says "at least 30". I found that the line was inside one big chunk together with steps 1 to 5 of the lab sheet, so its meaning got mixed with other topics. I tested 6 questions with different settings:

  | Chunk size | Top K | Questions correct |
  |------------|-------|-------------------|
  | 1000 | 6 | 4 / 6 |
  | **700** | **6** | **6 / 6** |
  | 500 | 8 | 4 / 6 |

  With 1000 the chunks were too big, and with 500 they were probably too small, so some information was split between chunks (the attention heads question that worked before failed at 500). 700 was the best balance, so I changed `config.py` and rebuilt the database.
- **Changing the prompt alone did not fix it.** I also tried a prompt that told the model that "at least" means the same as "minimum", but it still failed with 1000-character chunks. So the problem was the retrieval and the chunking, not the wording of the prompt.
- **A small LLM can still misread the context.** For the BLEU score, the right page was retrieved but the model gave 27.3 (the base model) instead of 28.4 (the big model), without saying which model it was. Both numbers were in the same table, and the 3B model picked one.
- **Vague questions give vague answers.** When I asked "what are the main tasks", the model listed the marking criteria from the assessment brief. A clearer question gives a better answer.
- **Everything runs locally.** The documents never leave my laptop and there is no API cost, which is important for private university documents. The downside is that answers take a few seconds on a CPU.

## Challenges and Solutions

| Challenge | How I fixed it |
|-----------|----------------|
| The system could not find the "minimum Q&A pairs" answer even though it was in Lab sheet 4. | Tested different chunk sizes and changed from 1000 to 700, then deleted `chroma_db` and ingested the documents again. |
| Changing the chunk size in `config.py` did not change the answers. | The chunk size is only used during ingestion, so I had to delete the old database and run `ingest.py` again. |
| Adding the same PDF twice could store duplicate chunks. | Made a fixed ID for each chunk from the file name, page and chunk number, so existing chunks are updated instead of duplicated. |
| The virtual environment (`rag_env`) and the database (`chroma_db`) would be uploaded to GitHub. | Added both to `.gitignore`. The database can always be rebuilt with `ingest.py`. |

## Learning Outcomes

- Understood how a RAG pipeline works: loading, chunking, embedding, storing, retrieving and generating.
- Learned how to use an embedding model and a vector database (ChromaDB) to search documents by meaning instead of exact words.
- Learned how to run LLMs locally with Ollama and connect them with LangChain.
- Learned that settings like chunk size and top K have a big effect on the results, and that they should be tested instead of guessed.
- Understood the difference between RAG and fine-tuning: RAG is better for answering factual questions from documents, because it uses the real text and can show the source.
- Learned how to build a simple web interface with Streamlit for uploading documents and chatting.

