# Final Reflection

**Module:** PUSL3205 - Large Language Models and Generative AI  
**Student Name:** Y.M.V.Gimhani  
**Student ID:** 10965223/33441

## Overview

Over the six laboratory sessions in this module, I moved step by step from traditional machine learning to building and using modern large language models. I started by training a simple sentiment classifier, then used an LLM to design a product with my group, built my own small Transformer from scratch, fine-tuned a pre-trained LLM, built a RAG system that answers questions from documents, and finally built AI agents that can use tools, remember information and take real actions such as creating calendar events.

Before this module, I mostly knew LLMs as chat tools that I used from the outside. Now I understand how they work inside, how they are trained, how they can be adapted to a specific task and how they can be connected to real data and real systems. The most important thing I learned is that an LLM on its own is powerful but not always reliable, and that a good AI system needs the right data, the right design and checks around the model.

## Reflection on Each Lab

### Lab 01 - Machine Learning

This lab gave me the foundation for the rest of the module. I learned how to clean text, explore a dataset and turn sentences into numbers using Bag of Words and TF-IDF. I trained Logistic Regression and Linear SVM models, and the best model (Linear SVM with TF-IDF) reached 80.7% accuracy.

What I remember most is when the model predicted *"I did not expect it to be this good"* as negative. This made me understand that counting words is not the same as understanding language, because the model ignores word order. I also learned that small details matter, for example that removing stopwords would have removed the word *not*, which is very important for sentiment. This lab made me curious about how models like Transformers can understand context, which I explored later in Lab 03.

**Key skills:** Text preprocessing, Bag of Words and TF-IDF, training Logistic Regression and SVM, evaluating with accuracy, precision, recall and F1-score.

### Lab 02 - LLMs in Everyday Life

In this group activity, my partner Imadi and I used an LLM as a product-development partner to design SpendSense, a budgeting app for Sri Lankan university students. I was responsible for the LLM research and the mock-up designs.

I learned how useful an LLM can be for brainstorming, researching a problem and finding weaknesses in an idea. For example, it pointed out that Google Play does not allow most apps to read SMS messages, which changed how we designed the app. But I also learned that we could not use its answers directly. Some suggestions were too general and did not fit our situation, and the final decisions, like the name and the main features, were made by us. This lab showed me that LLMs work best when they support human thinking instead of replacing it. It also improved my teamwork and communication skills.

**Key skills:** Using an LLM for problem research and idea generation, critiquing ideas, creating a user persona, designing app mock-ups, teamwork and presenting a product idea.

### Lab 03 - Tiny Transformer

This was the lab where I really understood how an LLM works inside. I built a small GPT-style Transformer from scratch in PyTorch, including the attention heads, multi-head attention, feed-forward layers, residual connections and layer normalization, and trained it on stories from the TinyStories dataset.

My model reached a validation perplexity of 3.64, and it learned the style of the stories, such as starting with "Once upon a time" and using names and dialogue. But the stories still did not make sense, because a model with less than one million parameters trained on a laptop cannot learn meaning. Through my experiments, I found that training for longer had the biggest effect on the results, much more than changing the number of heads. Seeing the loss go down and the text slowly improve helped me understand concepts like perplexity, overfitting and why real LLMs need so much data and computing power.

**Key skills:** Building a character-level tokenizer, implementing self-attention and a Transformer in PyTorch, training with AdamW, measuring loss and perplexity, running hyperparameter experiments, saving and loading a model.

### Lab 04 - Fine-Tuning

In this lab, I fine-tuned Qwen2.5-0.5B-Instruct with QLoRA on my own dataset of 40 question-answer pairs about a fictional computer shop. I was surprised that by loading the model in 4-bit and using LoRA, I only needed to train 1.75% of the parameters, and the training took less than a minute on a free GPU.

The most important lesson came from comparing the model before and after fine-tuning. The fine-tuned model gave perfect answers to questions from the training data, but for new questions it confidently made up wrong answers. For example, it said the warranty covers spilled tea, even though my own dataset says it does not. The training loss went down to almost zero, which I first thought was a good result, but I realised it actually meant the model had memorised the answers instead of learning the facts. This taught me that fine-tuning is good for teaching a style or format, but it is not a reliable way to give a model new knowledge.

**Key skills:** Creating an instruction dataset, configuring LoRA/QLoRA, fine-tuning with SFTTrainer on a cloud GPU, comparing models before and after training.

### Lab 05 - RAG Pipeline

This lab answered the problem I found in Lab 04. I built a University AI Assistant that searches PDF documents and gives the relevant parts to the LLM, so the answers come from real text and the source page is shown. I used Ollama to run the models locally, ChromaDB as the vector database and Streamlit to build a simple web app.

The part I learned the most from was when the system could not find the answer "at least 30 question-and-answer pairs" in Lab Sheet 4, even though it was clearly in the document. I investigated the problem and found that the line was inside one large chunk with other steps. I tested different chunk sizes and found that 700 characters worked best (6 out of 6 questions correct), compared with 4 out of 6 for 1000 and 500. This taught me that settings in a RAG system have a big effect, and that they should be tested properly instead of guessed. I also saw that RAG is much safer than fine-tuning for factual questions, because the system said it could not find the answer when the information was not in the documents, instead of making something up.

**Key skills:** Loading and chunking PDF documents, creating embeddings, using ChromaDB as a vector database, building a RAG pipeline with LangChain and Ollama, tuning the chunk size, building a Streamlit app.

### Lab 06 - AI Agents

In the final lab, I built AI agents that decide by themselves when and which tool to use. My agents could use a calculator, open Notepad, search files, remember facts about me in a SQLite database, search my Lab 05 knowledge base and create events in my real Google Calendar.

It was very satisfying to see the different labs come together, especially when my agent used the Lab 05 knowledge base as a tool to answer the same question that had failed before. However, this lab also showed me the risks of agents. The LLM sometimes reported the wrong result, for example saying a calendar event was created after I had rejected it. Because I had added a human approval step and safety checks in the code, my calendar was still protected. I learned that when an AI can take real actions, important rules must be enforced in the code and not only in the prompt, and that the user should always be able to see what really happened.

**Key skills:** Creating tools with LangChain, tool calling with a local LLM, building an agent loop, short-term and long-term (SQLite) memory, connecting to the Google Calendar API with OAuth 2.0, adding human approval for real actions.

## Challenges Faced

The biggest challenges were not about writing code, but about understanding why something was not working.

- **Environment and setup problems:** In Lab 03, Jupyter could not find PyTorch because the notebook kernel was using a different Python installation. In Lab 04, the free Colab GPU did not support bfloat16, so I had to use float16 and convert the LoRA weights. These problems taught me to read error messages carefully and check my environment before changing the code.
- **Limited computing power:** Training my Transformer on a laptop CPU took over two hours, and one long run was lost when the kernel restarted. I learned to plan long runs, make experiments lighter when needed and save results as I go.
- **Results that looked good but were not:** The near-zero loss in Lab 04 looked like success, but it was actually memorisation. This taught me not to trust a single number and to always test a model with new examples.
- **Debugging systems with many parts:** In Lab 05 and Lab 06, a wrong answer could come from the data, the chunking, the search, the prompt or the LLM itself. I learned to test each part separately to find the real cause, for example by checking which chunks were retrieved before blaming the LLM.
- **Unreliable small models:** The 3B model sometimes did not follow instructions, saved junk memories or misreported tool results. I fixed what I could with better prompts, filters and code checks, and I documented the limitations that I could not fully solve.
- **Keeping private data safe:** I had to make sure that Google credentials, my memory database and the module documents were not uploaded to GitHub, which I handled with `.gitignore`.

## Skills Gained

**Technical skills**
- Preparing text data and building machine learning models with Pandas, NLTK and Scikit-learn, and evaluating them with accuracy, precision, recall and F1-score
- Building a Transformer model from scratch in PyTorch and understanding attention, embeddings, loss and perplexity
- Fine-tuning a pre-trained LLM with LoRA and QLoRA using Hugging Face Transformers, PEFT and TRL on a cloud GPU
- Running LLMs locally with Ollama and building a RAG pipeline with embeddings, ChromaDB and LangChain
- Building AI agents with tool calling, short-term and long-term memory, and connecting them to a real API (Google Calendar) with OAuth 2.0
- Creating simple user interfaces with Gradio and Streamlit

**Practical and professional skills**
- Experimenting properly by changing one setting at a time and comparing the results
- Debugging step by step and finding the real cause of a problem
- Using Git and GitHub with feature branches, small commits and pull requests for each lab
- Writing clear documentation with results, screenshots and observations
- Thinking about AI safety, such as human approval, privacy and not trusting AI output without checking it
- Working in a team and using an LLM as a support tool while still making my own decisions

## Conclusion

This module completely changed how I see large language models. At the start, I thought an LLM was mainly a smart chatbot. Now I understand that it is a model that predicts the next token, that it can be adapted with fine-tuning, connected to real information with RAG, and extended with tools and memory to become an agent. Each lab built on the previous one, and by the end I was able to combine almost everything I had learned into one working system.

The most valuable lesson for me is that building a good AI system is not only about choosing a powerful model. It also depends on good data, careful testing, honest evaluation of the results and safety checks around the model, with a human still in control of important decisions. I also learned that every mistake I found, such as the memorised answers in Lab 04 or the missing chunk in Lab 05, taught me more than the parts that worked the first time.

In the future, I would like to use these skills to build useful applications, for example an assistant that helps students find information in university documents, like the system I built in Lab 05 and Lab 06. I would also like to try larger models with GPUs, use a validation set when fine-tuning, and improve my agents so that they are more reliable. I feel much more confident now to work with LLMs not just as a user, but as a developer who understands how they work and how to use them responsibly.
