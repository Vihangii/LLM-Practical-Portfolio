# Lab 03 - Building a Tiny Transformer

## Laboratory Session

**Lab Number:** 03  
**Title:** Building a Tiny Transformer  
**Topic:** Transformers, Self-Attention and Language Modelling  
**Tools:** Python, PyTorch, Jupyter Notebook

## Objective

The objective of this lab is to build and train a small GPT-style Transformer language model from scratch in PyTorch. The model works at the character level and learns to write short children's stories. The lab also looks at how the main hyperparameters (number of layers, number of attention heads and training iterations) change the results.

## Dataset

**TinyStories** - roneneldan/TinyStories on Hugging Face
https://huggingface.co/datasets/roneneldan/TinyStories

TinyStories is a dataset of short stories written in simple English, using words that a young child would understand. To keep the download small, I only loaded the first training file (529,930 stories) and the validation file (21,990 stories). For training, I used the first 5,000 clean stories (about 4.2 million characters). Empty stories and stories with broken characters (such as `â€™`) were skipped.

## What Was Built

A decoder-only Transformer (the same design as GPT, just much smaller) with:

| Part | Details |
|------|---------|
| Tokenizer | Character-level, 77 characters in the vocabulary |
| Embeddings | Token embedding + position embedding (128 dimensions) |
| Transformer blocks | 4 blocks, each with masked multi-head self-attention (4 heads) and a feed-forward network |
| Other parts | Residual connections, Layer Normalization, Dropout (0.1) |
| Output | Linear layer that gives a score for each of the 77 characters |
| Size | 827,981 parameters |

Training settings: context length (block size) 128, batch size 32, AdamW optimizer with learning rate 3e-4, 3000 training steps.

## Tasks and Implementation

Notebook: [Lab3_Tiny_Transformer.ipynb](notebooks/Lab3_Tiny_Transformer.ipynb)

| Step | Task | What was done |
|------|------|---------------|
| 1 | Load and explore the dataset | Loaded TinyStories, looked at sample stories and found the average story length (901 characters / 176 words). Plotted a histogram of story lengths. |
| 2 | Character tokenizer | Built the vocabulary (77 characters), the `stoi` / `itos` dictionaries and the `encode` / `decode` functions. Stories are separated with `<\|endoftext\|>`. |
| 3 | Prepare the data | Converted the text into a tensor, split it 90% train / 10% validation and wrote `get_batch` to create input and target sequences (the target is the input shifted by one character). |
| 4 | Build the model | Wrote the `Head`, `MultiHeadAttention`, `FeedForward`, `Block` and `TinyTransformer` classes, and tested the model before training. |
| 5 | Training setup | Put all hyperparameters in one `config` dictionary and created the loss function (Cross Entropy) and the AdamW optimizer. |
| 6 | Train the model | Trained for 3000 steps and checked the train and validation loss every 300 steps. |
| 7 | Loss curves | Plotted the train and validation loss and checked for overfitting. |
| 8 | Perplexity | Calculated the final validation loss over 200 batches and the perplexity. |
| 9 | Generate stories | Generated stories from 3 prompts at temperatures 0.5, 0.8 and 1.0. |
| 10 | Experiments | Trained new models with 2 layers, 2 heads, 250 iterations and 1000 iterations and compared them with a 500-iteration baseline. |
| 11 | Save and load | Saved the model, vocabulary and config to `tiny_transformer.pt`, loaded it into a new model and checked that the weights and the generated text were the same. |
| 12 | Gradio demo (optional) | Made a simple web page where you can type a prompt and change the temperature and story length. |
| 13 | Mechanisms used to improve performance | Explained residual connections, layer normalization, multi-head attention, positional embeddings, causal masking, dropout, AdamW, the learning rate and validation monitoring, and how model size, data size and tokenization (character vs subword) affected my results. |

## How to Run

**On a laptop (CPU)**

1. Install the libraries from the `Lab-03-Tiny-Transformer` folder:
   ```
   pip install -r requirements.txt
   ```
2. Open `notebooks/Lab3_Tiny_Transformer.ipynb` in Jupyter.
3. Choose a kernel that has PyTorch installed.
4. Click **Kernel > Restart Kernel and Run All Cells**.

On my laptop CPU, the full run took around 2.5 hours (106 minutes for the main training and about 40 minutes for the experiments).

**On Google Colab (GPU)**

1. Upload the notebook to Colab and choose **Runtime > Change runtime type > T4 GPU**.
2. Uncomment the `pip install` line in the first code cell.
3. Add a cell at the top with `!mkdir -p ../results`, because the notebook saves the plots and the model to `../results`.
4. Click **Runtime > Run all**. With a GPU, it should only take a few minutes.

## Results and Evidence

Results folder: [results/](results/)

**Main model (Steps 6-8)**

| Metric | Result |
|--------|--------|
| Final train loss | 1.3007 |
| Final validation loss | **1.2910** |
| Validation perplexity | **3.64** |
| Perplexity before training | about 77 (random guessing) |
| Training time | 106 minutes on CPU |

**Loss curves**

![Loss Curve](results/loss_curve.png)

**Story lengths in the dataset**

![Story Length Histogram](results/story_length_histogram.png)

**Sample story** (prompt "Once upon a time", temperature 0.5)

> Once upon a time there started to play the beautiful of the from that saw the was so happy and the becan when to play and he said something his of the had her had a big like to her in the could black.

**Experiments (Step 10)**

| Experiment | Layers | Heads | Iterations | Parameters | Val loss | Perplexity |
|------------|--------|-------|------------|------------|----------|------------|
| Baseline | 4 | 4 | 500 | 827,981 | 2.1923 | 8.96 |
| (a) 2 layers | 2 | 4 | 500 | 432,205 | 2.2683 | 9.66 |
| (b) 2 heads | 4 | 2 | 500 | 827,981 | 2.1668 | 8.73 |
| (c) 250 iters | 4 | 4 | 250 | 827,981 | 2.3418 | 10.40 |
| (c) 1000 iters | 4 | 4 | 1000 | 827,981 | 1.7954 | 6.02 |

![Experiments Validation Loss](results/experiments_val_loss.png)

**Save and load (Step 11):** all weights were identical after loading, and the loaded model generated exactly the same text as the original model.

**Gradio demo (Step 12)**

The demo runs locally at http://127.0.0.1:7860. You can type the start of a story, change the temperature and the length, and click **Submit** to generate a story.

![Gradio Demo](results/gradio_demo.png)

## Observations

- The model did not overfit. The gap between the train and validation loss was always less than 0.02, and the validation loss kept going down until the end of training. This means that training for longer would most likely make the model better.
- The loss dropped very fast in the first 300 steps (4.49 to 2.31) and then improved more slowly.
- A perplexity of 3.64 means the model is about as unsure as choosing between 3.6 characters, instead of 77 at the start. But the stories still have many made-up words, because a small mistake at each character adds up over a long story.
- The model learned the style of TinyStories. It starts with "Once upon a time" or "One day", uses names like Lily, Timmy and Ben, uses quotation marks for dialogue and writes short paragraphs. It did not learn to write a story that makes sense from start to end.
- Low temperature (0.5) gave more real words but was repetitive. High temperature (1.0) gave more variety but many invented words. 0.5 to 0.8 worked best.
- The number of training iterations had the biggest effect on the results. Going from 250 to 1000 iterations lowered the validation loss from 2.34 to 1.80.
- 2 layers gave a worse loss than 4 layers but trained in about half the time. Changing the number of heads did not change the number of parameters, and the result was almost the same.
- Training on a CPU is slow. One full run took about 2.5 hours, so I had to make the experiments in Step 10 lighter by checking the loss every 100 steps instead of every 50.

## Learning Outcomes

- Understood how a GPT-style Transformer works, including self-attention, masked (causal) attention, multi-head attention, feed-forward layers, residual connections and layer normalization.
- Learned how to build a character-level tokenizer and prepare text data for next-character prediction.
- Learned how to train a language model in PyTorch with a training loop, the AdamW optimizer and train / validation loss monitoring.
- Learned how to use validation loss and perplexity to evaluate a language model and check for overfitting.
- Understood how temperature changes the generated text.
- Saw how model size and training time affect the results, and why real language models need much more data, bigger models and GPUs.

## Files Included

| File | Description |
|------|-------------|
| [notebooks/Lab3_Tiny_Transformer.ipynb](notebooks/Lab3_Tiny_Transformer.ipynb) | The full notebook with code, outputs and discussion |
| [requirements.txt](requirements.txt) | Libraries needed to run the notebook |
| [results/loss_curve.png](results/loss_curve.png) | Train and validation loss of the main model |
| [results/story_length_histogram.png](results/story_length_histogram.png) | Histogram of story lengths in the dataset |
| [results/experiments_val_loss.png](results/experiments_val_loss.png) | Validation loss of the Step 10 experiments |
| [results/gradio_demo.png](results/gradio_demo.png) | Screenshot of the Gradio story generator |
| [results/tiny_transformer.pt](results/tiny_transformer.pt) | Saved model (weights, config and vocabulary, about 4.4 MB) |

## References

- Eldan, R. and Li, Y. (2023) 'TinyStories: How Small Can Language Models Be and Still Speak Coherent English?', *arXiv preprint* arXiv:2305.07759.
- Vaswani, A. et al. (2017) 'Attention Is All You Need', *Advances in Neural Information Processing Systems*, 30.
- Paszke, A. et al. (2019) 'PyTorch: An Imperative Style, High-Performance Deep Learning Library', *Advances in Neural Information Processing Systems*, 32.
