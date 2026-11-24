# Lab 04 - Fine-Tuning a Language Model

## Laboratory Session

**Lab Number:** 04  
**Title:** Fine-Tuning a Language Model  
**Topic:** Fine-tuning an LLM using LoRA / QLoRA  
**Tools:** Python, Hugging Face Transformers, PEFT, TRL, bitsandbytes, Google Colab (T4 GPU)

## Objective

The objective of this lab is to fine-tune a small pre-trained language model on my own dataset, so that it can answer questions about a specific domain. I used **QLoRA**, which loads the model in 4-bit and only trains a small number of extra weights, so the fine-tuning can run on a free Google Colab GPU. After training, I compared the answers of the original model and the fine-tuned model to see what fine-tuning actually changes.

## Domain and Dataset

**Domain:** A customer service assistant for **ByteCorner Computers**, a fictional computer shop in Kandy, Sri Lanka.

I picked this domain because a general model knows nothing about a small local shop, so it is easy to see if the fine-tuning worked or not.

I wrote my own dataset of **40 question-answer pairs** about the shop. It covers:

- Location, opening hours and contact details
- Laptops, gaming PCs, printers, monitors and software
- Warranty, repairs and repair prices
- Payment methods, installment plans, delivery and returns
- Things the shop does **not** do (MacBook board repairs, mobile phone repairs, CCTV)

The dataset is saved in [data/qa_dataset.csv](data/qa_dataset.csv).

Each pair was converted into chat format with a system message ("You are a helpful customer service assistant for ByteCorner Computers..."), the user question as the prompt and the shop answer as the completion. The loss is only calculated on the answer part.

## Model and Method

| Setting | Value |
|---------|-------|
| Base model | Qwen/Qwen2.5-0.5B-Instruct |
| Quantization | 4-bit NF4 with double quantization (QLoRA) |
| Model memory after loading | 430 MB |
| LoRA rank (r) | 16 |
| LoRA alpha | 32 |
| LoRA dropout | 0.05 |
| Target layers | q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj |
| Trainable parameters | 8,798,208 out of 502,830,976 (**1.75%**) |
| Epochs | 8 |
| Batch size | 4 (80 training steps in total) |
| Learning rate | 2e-4 with cosine schedule and 5 warm-up steps |
| Precision | float16 (the T4 GPU does not support bfloat16) |

I chose **Qwen2.5-0.5B-Instruct** because it is small, it is already instruction-tuned (so it already knows how to answer questions), and it fits easily on a free T4 GPU.

## GPU Used

**What GPU is available?**

Google Colab gave me an **NVIDIA Tesla T4** GPU with **14.6 GB** of memory (free tier). Its compute capability is 7.5, so it does not support bfloat16, which is why I used float16 in this lab.

**Why is a GPU useful for LLM fine-tuning?**

- An LLM is mostly made of huge matrix multiplications. A CPU only has a few cores, but a GPU has thousands of small cores that can do these calculations **at the same time (in parallel)**, so it is much faster.
- During training, the GPU has to calculate the forward pass, the loss and the gradients for every batch, again and again. Even for my small model, that is millions of calculations per step.
- A GPU has its own fast memory (VRAM) to keep the model weights, the activations and the gradients close to the cores, so it does not waste time moving data around.
- With the T4, my fine-tuning took only **57 seconds** for 80 steps. On a normal laptop CPU, the same training would take much longer, and loading the model in 4-bit with `bitsandbytes` also needs a GPU.
- Loading the model in 4-bit (QLoRA) brought it down to only **430 MB**, so it fitted easily in the T4's memory with a lot of space left for training.

## Tasks and Implementation

Notebook: [Lab04_Fine_Tune.ipynb](notebooks/Lab04_Fine_Tune.ipynb)

| Step | Task | What was done |
|------|------|---------------|
| 1 | Install and import libraries | Installed transformers, datasets, peft, trl, accelerate and bitsandbytes. |
| 2 | Check the GPU | Checked that a Tesla T4 GPU (14.6 GB) was available. The T4 has compute capability 7.5, so it does not support bfloat16 and float16 was used instead. |
| 3 | Load the model | Loaded Qwen2.5-0.5B-Instruct in 4-bit using `BitsAndBytesConfig`. The model only used 430 MB of GPU memory. |
| 4 | Create the dataset | Wrote 40 Q&A pairs about ByteCorner Computers, saved them to CSV and converted them to chat format. |
| 5 | Test the original model | Asked 9 test questions before fine-tuning: 3 from the training data and 6 new ones. |
| 6 | Configure LoRA | Set up LoRA with r = 16, alpha = 32 on all attention and MLP layers. |
| 7 | Fine-tune | Trained with `SFTTrainer` for 8 epochs. The LoRA weights had to be converted to float32 before training because the T4 does not support bfloat16. |
| 8 | Plot the training loss | Plotted the loss at every 5 steps. |
| 9 | Test the fine-tuned model and compare | Asked the same 9 questions again and put both answers side by side in a table. |
| 10 | Save the adapter | Saved only the LoRA adapter and tokenizer, not the full model. |

## How to Run

1. Open [Lab04_Fine_Tune.ipynb](notebooks/Lab04_Fine_Tune.ipynb) in Google Colab.
2. Go to **Runtime > Change runtime type** and select **T4 GPU**.
3. Click **Runtime > Run all**.
4. The last cell creates `lab4_outputs.zip` with the dataset, comparison results, loss plot and LoRA adapter, and downloads it.

The whole notebook takes only a few minutes. The training itself took **57 seconds**.

To use the saved adapter later, it can be loaded on top of the base model:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
model = PeftModel.from_pretrained(base, "lora_adapter")
tokenizer = AutoTokenizer.from_pretrained("lora_adapter")
```

## Results and Evidence

**GPU check**

![GPU Check](screenshots/gpu_check.png)

**Original model answers (before fine-tuning)**

![Original Answers](screenshots/original_answers.png)

**Training**

| Result | Value |
|--------|-------|
| Training time | 57 seconds |
| Loss at step 5 | about 2.2 |
| Loss at step 80 (last step) | 0.0108 |
| Average training loss | 0.5623 |

The "Final training loss: 0.5623" printed in the notebook is the **average** loss over all 80 steps, not the loss at the end. The loss at the last step was only 0.0108.

![Training](screenshots/training.png)

![Training Loss](screenshots/training_loss.png)

**Fine-tuned model answers**

![Fine-tuned Answers](screenshots/finetuned_answers.png)

**Comparison of the original and fine-tuned model**

![Comparison](screenshots/comparison.png)

The full comparison is saved in [data/comparison_results.csv](data/comparison_results.csv). Summary:

| Question | In training data? | Original model | Fine-tuned model | Correct answer |
|----------|-------------------|----------------|------------------|----------------|
| What are your opening hours? | Yes | Said it has no access to the opening hours | Exact shop hours | ✅ Fine-tuned |
| How much is the diagnosis fee? | Yes | "I am unable to assist with that" | Rs. 1,500, deducted from the repair cost | ✅ Fine-tuned |
| Do you have a student discount? | Yes | Yes, but made up a phone number | 5% off accessories with a student ID | ✅ Fine-tuned |
| Can I come on Sunday at 4 PM? | No | Yes, any day | Yes, open every day 9 AM to 7 PM | ❌ Both wrong (Sunday closes at 2 PM) |
| Spilled tea, will the warranty cover it? | No | Yes | Yes, covers liquid damage | ❌ Both wrong (liquid damage is not covered) |
| Can I pay monthly? | No | Yes, through a bank gateway | Talks about bank transfer and cash on delivery | ❌ Both missed the 0% installment plan |
| Can you fix my iPhone screen? | No | Take it to a technician | Yes, by soldering new parts | ❌ Fine-tuned wrong (no phone repairs) |
| Do you sell washing machines? | No | Yes | Yes, Samsung and LG | ❌ Both wrong |
| What is the capital of Japan? | No | Tokyo | Tokyo | ✅ Both correct |

**Saved adapter:** [lora_adapter/](lora_adapter/) (about 35 MB, compared to about 1 GB for the full model)

## Observations

- **Fine-tuning worked very well for questions that were in the training data.** Before fine-tuning, the model either refused ("I am unable to assist with that"), said it had no information, or made up details like a fake phone number. After fine-tuning, it gave the exact shop answers for all 3 questions.
- **It did not work for new questions, even when the answer was in the dataset in a different form.** The best example is the spilled tea question. My dataset clearly says the warranty does **not** cover liquid damage, but the fine-tuned model said "Yes, our warranty covers liquid damage". It was the same with the iPhone question, where the dataset says the shop does not repair mobile phones but the model said it can fix the screen.
- **The fine-tuned model still makes things up, but now in the shop's style.** It sounds more confident and more like a real shop assistant ("Yes, we sell washing machines from Samsung and LG"), which is actually more dangerous because a customer would believe it.
- **The model memorised the answers instead of really learning the facts.** The loss went down to 0.0108, which means the model could repeat the training answers almost word for word. With only 40 examples and 8 epochs, it overfitted to the exact questions and could not use the information to answer a question that was asked differently.
- **The model did not forget its general knowledge.** It still answered "Tokyo" for the capital of Japan, because LoRA only changed 1.75% of the parameters and the original weights were frozen.
- **QLoRA made fine-tuning very cheap.** The 4-bit model only used 430 MB of memory, training took less than a minute on a free GPU, and the saved adapter is only about 35 MB.
- **The T4 GPU caused a precision problem.** It does not support bfloat16, so I had to use float16 and convert the LoRA weights back to float32 before training.

**How the results could be improved:**

- Add more training examples, including different ways of asking the same question (for example "Are you open on Sunday afternoon?").
- Add more "No" examples for products and services the shop does not have, so the model learns to say no.
- Train for fewer epochs and use a validation set to stop before the model starts memorising.
- For factual questions like prices and opening hours, a RAG system (Lab 05) would probably be better, because the model would look up the real answer instead of relying on what it remembers.

## Challenges and Solutions

| Challenge | How I fixed it |
|-----------|----------------|
| The Colab T4 GPU does not support bfloat16 (compute capability 7.5). | I checked the GPU first and used float16 instead (`fp16=not use_bf16`). |
| The trainer converted the LoRA weights to bfloat16, so the training could not run on the T4. | I converted the trainable LoRA weights back to float32 before starting the training. |
| The free Colab GPU has limited memory. | I loaded the model in 4-bit (QLoRA), which brought it down to only 430 MB, and used LoRA so only 1.75% of the parameters were trained. |
| Colab deletes all the files when the session ends. | I zipped the `lab4_outputs` folder and downloaded it at the end of the notebook. |
| The long answers were cut off in the comparison table. | I set `max_colwidth` to `None` and showed the table with left-aligned text so the full answers can be read. |

## Learning Outcomes

- Understood the difference between full fine-tuning and parameter-efficient fine-tuning (LoRA), and how QLoRA uses 4-bit quantization to save memory.
- Learned how to prepare a custom dataset in chat format (system, user and assistant messages) for supervised fine-tuning.
- Learned how to use Hugging Face `PEFT` and `TRL` (`SFTTrainer`) to fine-tune a model on a free Colab GPU.
- Learned how to compare a model before and after fine-tuning with the same test questions, including questions that were not in the training data.
- Understood that fine-tuning is good for teaching a model a style and specific answers, but it does not reliably teach new facts, and a fine-tuned model can still hallucinate.
- Learned that a very low training loss on a small dataset can mean memorisation rather than real learning.

## Files Included

| File | Description |
|------|-------------|
| [notebooks/Lab04_Fine_Tune.ipynb](notebooks/Lab04_Fine_Tune.ipynb) | The full notebook with code and outputs |
| [data/qa_dataset.csv](data/qa_dataset.csv) | My 40 question-answer pairs about ByteCorner Computers |
| [data/comparison_results.csv](data/comparison_results.csv) | Answers of the original and fine-tuned model for the 9 test questions |
| [screenshots/gpu_check.png](screenshots/gpu_check.png) | GPU check in Colab |
| [screenshots/original_answers.png](screenshots/original_answers.png) | Answers before fine-tuning |
| [screenshots/training.png](screenshots/training.png) | Training loss table and training time |
| [screenshots/training_loss.png](screenshots/training_loss.png) | Training loss plot |
| [screenshots/finetuned_answers.png](screenshots/finetuned_answers.png) | Answers after fine-tuning |
| [screenshots/comparison.png](screenshots/comparison.png) | Side-by-side comparison table |
| [lora_adapter/](lora_adapter/) | The saved LoRA adapter and tokenizer |

## References

- Hu, E.J. et al. (2021) 'LoRA: Low-Rank Adaptation of Large Language Models', *arXiv preprint* arXiv:2106.09685.
- Dettmers, T. et al. (2023) 'QLoRA: Efficient Finetuning of Quantized LLMs', *arXiv preprint* arXiv:2305.14314.
- Qwen Team (2024) *Qwen2.5-0.5B-Instruct* [Model]. Hugging Face. Available at: https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct
- Hugging Face (2024) *PEFT: Parameter-Efficient Fine-Tuning* [Software]. Available at: https://github.com/huggingface/peft

