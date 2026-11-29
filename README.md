# LLM Practical Portfolio

**Module:** PUSL3205 - Large Language Models and Generative AI  
**Assessment:** P1 - Practical Portfolio (Individual)  
**Student Name:** Y.M.V.Gimhani  
**Student ID:** 10965223/33441

---

## About this Repository

This repository is my practical portfolio for the PUSL3205 module. It contains all the work I completed during the six laboratory sessions, from traditional machine learning to building my own Transformer, fine-tuning an LLM, creating a RAG system and building AI agents.

Each lab has its own folder with a README that explains the objective, what I did, the results with screenshots, my observations and what I learned. This main README gives a short summary of each lab and the most important results. My final reflection on the whole module is in [Final-Reflection.md](Final-Reflection.md).

## Laboratory Sessions

| Lab | Title | Main Tools | Key Result | Folder |
|-----|-------|-----------|------------|--------|
| 01 | Sentiment Analysis Using Traditional Machine Learning | Scikit-learn, NLTK, TF-IDF | 80.7% accuracy (Linear SVM + TF-IDF) | [Lab-01-Machine-Learning](Lab-01-Machine-Learning/) |
| 02 | AI in Everyday Challenges (Group Activity) | LLM as a product partner | SpendSense app concept and presentation | [Lab-02-LLM-Everyday-Life](Lab-02-LLM-Everyday-Life/) |
| 03 | Building a Tiny Transformer | PyTorch, TinyStories | Validation perplexity of 3.64 | [Lab-03-Tiny-Transformer](Lab-03-Tiny-Transformer/) |
| 04 | Fine-Tuning a Language Model | QLoRA, PEFT, Qwen2.5-0.5B | Trained only 1.75% of the parameters in 57 seconds | [Lab-04-Fine-Tune](Lab-04-Fine-Tune/) |
| 05 | Retrieval-Augmented Generation (RAG) Pipeline | Ollama, ChromaDB, LangChain, Streamlit | 6/6 test questions correct after tuning the chunk size | [Lab-05-RAG-Pipeline](Lab-05-RAG-Pipeline/) |
| 06 | Building a Tool-Using AI Agent with Ollama | Ollama, LangChain tools, SQLite, Google Calendar API | Agents chose the right tool from up to 6 tools | [Lab-06-AI-Agents](Lab-06-AI-Agents/) |

---

## Lab 01 - Sentiment Analysis Using Traditional Machine Learning

I built a model that predicts whether a review sentence is positive or negative, using 3,000 sentences from Amazon, IMDb and Yelp. I cleaned the text, removed 17 duplicate sentences, converted the text into Bag of Words and TF-IDF features and trained Logistic Regression and Linear SVM models.

| Features | Model | Accuracy | F1-Score |
|----------|-------|----------|----------|
| TF-IDF | Linear SVM | **0.8074** | **0.8080** |
| BoW | Linear SVM | 0.7973 | 0.7960 |
| BoW | Logistic Regression | 0.7956 | 0.7925 |
| TF-IDF | Logistic Regression | 0.7873 | 0.7851 |

![Lab 01 model results](Lab-01-Machine-Learning/screenshots/07_model_results.png)

**Key learning:** All models scored around 80%, but they failed on sentences like *"I did not expect it to be this good"*. Word-count models ignore word order, so they cannot understand negation or sarcasm. This showed me why context-aware models like Transformers are needed.

**Challenges and how I fixed them:**

| Challenge | How I fixed it |
|-----------|----------------|
| Only 748 of the 1,000 IMDb sentences loaded, because some sentences contain quote marks | Used `quoting=3` when reading the file, so all 1,000 sentences loaded |
| NLTK's stopword list removes words like *not* and *no*, which are important for sentiment | Removed stopwords only for the word-frequency analysis, not for training the model |

---

## Lab 02 - AI in Everyday Challenges (Group Activity)

**Group members:** Y.M.V.Gimhani and Imadi Rajapaksha (Group 8 - The Budget-Challenged Student)

We used an LLM as a product-development partner to design **SpendSense**, an AI budgeting app for Sri Lankan university students. The LLM helped us research the problem, generate and critique ideas, create a user persona (Nethmi Perera) and suggest names. The final app idea includes voice and receipt logging, automatic categories, a daily "safe to spend" amount, an AI chat and saving challenges. We also designed five mock-up screens and a presentation ([SpendSense-presentation.pdf](Lab-02-LLM-Everyday-Life/SpendSense-presentation.pdf)).

![SpendSense home screen](Lab-02-LLM-Everyday-Life/screenshots/mockup-01-home.png)

**Key learning:** The LLM was very useful for brainstorming and finding weaknesses in our idea, but we could not use its answers directly. The final decisions were made by us after discussing each answer.

**Challenges and how we fixed them:**

| Challenge | How we fixed it |
|-----------|-----------------|
| The LLM pointed out that Google Play does not allow most apps to read SMS messages, so automatic tracking would not work | Added voice and receipt logging, and a "share SMS" option, instead of relying only on SMS |
| Our first idea had too many features for a first version | Focused the core of the app on quick logging, categories and the daily safe-to-spend amount |

---

## Lab 03 - Building a Tiny Transformer

I built a GPT-style character-level Transformer from scratch in PyTorch and trained it on 5,000 stories from the TinyStories dataset.

| Setting / Result | Value |
|------------------|-------|
| Model | 4 layers, 4 attention heads, 128 embedding size |
| Parameters | 827,981 |
| Vocabulary | 77 characters |
| Training | 3,000 steps, 106 minutes on CPU |
| Final validation loss | **1.2910** |
| Validation perplexity | **3.64** (77 before training) |

![Lab 03 loss curve](Lab-03-Tiny-Transformer/results/loss_curve.png)

I also tested different numbers of layers, heads and training iterations. Training for longer had the biggest effect, and the model did not overfit. Finally, I saved the model and made a Gradio demo to generate stories.

![Lab 03 Gradio demo](Lab-03-Tiny-Transformer/results/gradio_demo.png)

**Key learning:** The model learned the style of the stories (for example "Once upon a time", names and dialogue) but not their meaning. I understood how attention, positional embeddings, residual connections, layer normalization and dropout work together.

**Challenges and how I fixed them:**

| Challenge | How I fixed it |
|-----------|----------------|
| Jupyter showed "No module named torch" | The kernel was using a different Python installation without PyTorch, so I registered a new kernel with the correct Python 3.11 environment |
| Some stories were empty or had broken characters (such as `â€™`) | Filtered out empty and non-ASCII stories before building the vocabulary |
| Training on CPU was very slow, and a full run took over 2 hours | Made the Step 10 experiments lighter by checking the loss every 100 steps instead of every 50 |

---

## Lab 04 - Fine-Tuning a Language Model

I fine-tuned **Qwen2.5-0.5B-Instruct** with **QLoRA** on my own dataset of 40 question-answer pairs about a fictional computer shop (ByteCorner Computers), using a free Google Colab T4 GPU.

| Result | Value |
|--------|-------|
| Model memory (4-bit) | 430 MB |
| Trainable parameters | 8.8 million (1.75% of the model) |
| Training time | 57 seconds |
| Training loss | about 2.2 → 0.0108 |

![Lab 04 comparison](Lab-04-Fine-Tune/screenshots/comparison.png)

**Key learning:** After fine-tuning, the model gave the exact shop answers for questions in the training data. But for new questions it made up confident wrong answers, for example saying the warranty covers spilled tea, even though my dataset says it does not. Fine-tuning taught the model a style and specific answers, but not reliable facts.

**Challenges and how I fixed them:**

| Challenge | How I fixed it |
|-----------|----------------|
| The Colab T4 GPU does not support bfloat16 | Used float16 for training instead |
| The trainer converted the LoRA weights to bfloat16, so training could not run on the T4 | Converted the trainable LoRA weights back to float32 before training |
| The free GPU has limited memory | Loaded the model in 4-bit (QLoRA) and used LoRA, so only 1.75% of the parameters were trained |
| Colab deletes all files when the session ends | Zipped the outputs and downloaded them at the end of the notebook |

---

## Lab 05 - Retrieval-Augmented Generation (RAG) Pipeline

I built a **University AI Assistant** that answers questions from PDF documents and shows the source file and page for every answer. Everything runs locally on my laptop.

- **Embedding model:** qwen3-embedding:0.6b (Ollama)
- **LLM:** llama3.2:3b (Ollama)
- **Vector database:** ChromaDB (118 chunks)
- **Interface:** Streamlit app with PDF upload
- **Documents:** *Attention Is All You Need*, Lab Sheet 4 and the PUSL3205 assessment brief

![Lab 05 chat window](Lab-05-RAG-Pipeline/screenshots/chat_window.png)

When a question was not in the documents, the system said it could not find the answer instead of making one up:

![Lab 05 not found](Lab-05-RAG-Pipeline/screenshots/rag_not_found.png)

**Key learning:** At first the system could not find "at least 30 Q&A pairs" in Lab Sheet 4. I tested different chunk sizes (1000 → 4/6 correct, **700 → 6/6**, 500 → 4/6) and fixed it. RAG solved the main problem from Lab 04, because the answers come from real text with sources.

**Challenges and how I fixed them:**

| Challenge | How I fixed it |
|-----------|----------------|
| The system could not find "at least 30 Q&A pairs" in Lab Sheet 4, because the line was mixed with other steps in one big chunk | Tested different chunk sizes and changed from 1000 to 700 characters |
| Changing the chunk size in `config.py` did not change the answers | The chunk size is only used during ingestion, so I deleted the old database and ingested the documents again |
| The virtual environment, the database and the module documents would be uploaded to GitHub | Added `rag_env/`, `chroma_db/` and `data/uploads/` to `.gitignore` |

---

## Lab 06 - Building a Tool-Using AI Agent with Ollama

I built AI agents with Llama 3.2 3B that decide **when and which tool to use**, in four parts:

| Part | Agent | Tools |
|------|-------|-------|
| A | Calculator and multi-tool agent | Calculator, date/time, Notepad, file search, create file, system info |
| B | Memory agent | Short-term memory and long-term SQLite memory |
| C | RAG agent | Reuses my Lab 05 knowledge base as a tool |
| D | Google Calendar agent | Reads today's schedule and creates events with human approval |

The Part C agent used my Lab 05 knowledge base to answer the same question that first failed in Lab 05:

![Lab 06 RAG agent](Lab-06-AI-Agents/screenshots/part_c_rag_2.png)

The Part D agent created a real Google Calendar event, but only after I approved it:

![Lab 06 calendar agent](Lab-06-AI-Agents/screenshots/part_d_create_event.png)

**Key learning:** The agents chose the correct tool for almost every request. However, the LLM sometimes misreported tool results, for example saying an event was created after I rejected it. The checks in my code still protected my files and calendar, so important safety rules must be enforced in code, not only in the prompt.

**Challenges and how I fixed them:**

| Challenge | How I fixed it |
|-----------|----------------|
| The memory agent saved questions as junk "facts" (for example *"User does not have a name mentioned"*) | Added a filter that removes these, and used few-shot examples in the prompt |
| Memory search missed different word forms (*interests* did not match *interested*) | Compared word stems instead of exact words |
| The LLM said a file or event was created when the tool had refused or I had rejected it | Kept human approval and the safety checks in the code, so my files and calendar stayed safe, and showed the real `[TOOL RESULT]` in the terminal |
| Google credentials and personal memory data could be uploaded to GitHub | Added `credentials.json`, `token.json` and `student_memory.db` to `.gitignore` |

---

## How the Labs Connect

1. **Lab 01** showed the limits of word-count models → so in **Lab 03** I built a Transformer that understands context.
2. **Lab 03** showed that a tiny model learns style but not meaning → so in **Lab 04** I fine-tuned a real pre-trained model.
3. **Lab 04** showed that fine-tuning cannot reliably add facts → so in **Lab 05** I used RAG to look facts up from documents.
4. **Lab 05's** knowledge base became a tool for the **Lab 06** agents, which combine LLMs with tools, memory and real-world actions.
5. **Lab 02** showed how LLMs can be used in everyday problem-solving, which I later turned into real working systems.

## Repository Structure

```
LLM-Practical-Portfolio/
├── README.md
├── Final-Reflection.md
├── Lab-01-Machine-Learning/
│   ├── README.md
│   ├── data/
│   ├── notebook/
│   └── screenshots/
├── Lab-02-LLM-Everyday-Life/
│   ├── README.md
│   ├── SpendSense-presentation.pdf
│   ├── group-activity/
│   │   ├── group-members.md
│   │   ├── activity-outcomes.md
│   │   └── discussion-summary.md
│   └── screenshots/
├── Lab-03-Tiny-Transformer/
│   ├── README.md
│   ├── requirements.txt
│   ├── notebooks/
│   └── results/
├── Lab-04-Fine-Tune/
│   ├── README.md
│   ├── notebooks/
│   ├── data/
│   ├── lora_adapter/
│   └── screenshots/
├── Lab-05-RAG-Pipeline/
│   ├── README.md
│   ├── requirements.txt
│   ├── config.py, ingest.py, rag_pipeline.py, app.py
│   ├── data/
│   └── screenshots/
└── Lab-06-AI-Agents/
    ├── README.md
    ├── requirements.txt
    ├── part_a_calculator_agent.py, part_a_multi_tool_agent.py
    ├── part_b_memory_agent.py, part_c_rag_agent.py, part_d_calendar_agent.py
    └── screenshots/
```

## Tools and Technologies

| Area | Tools |
|------|-------|
| Programming | Python, Jupyter Notebook, Google Colab, VS Code |
| Data and machine learning | Pandas, NumPy, NLTK, Scikit-learn, Matplotlib, Seaborn |
| Deep learning | PyTorch, Hugging Face Datasets, Gradio |
| Fine-tuning | Hugging Face Transformers, PEFT (LoRA), TRL, bitsandbytes (QLoRA) |
| Local LLMs | Ollama (Llama 3.2 3B, Qwen3-Embedding) |
| RAG | LangChain, ChromaDB, PyMuPDF, Streamlit |
| Agents | LangChain tool calling, SQLite, pyautogui, Google Calendar API (OAuth 2.0) |
| Version control | Git, GitHub (feature branches and pull requests for each lab) |

## How to Run the Labs

- **Labs 01, 03 and 04** are Jupyter notebooks. Lab 04 needs a GPU, so it was run on Google Colab.
- **Labs 05 and 06** are Python scripts that use local models. Install [Ollama](https://ollama.com), download the models with `ollama pull llama3.2:3b` and `ollama pull qwen3-embedding:0.6b`, then install the libraries with `pip install -r requirements.txt` in each lab folder.
- Each lab README has the full steps.

Private files such as Google credentials, login tokens, the memory database, the vector database and the virtual environment are not uploaded (see `.gitignore`).
