# AG News Transformer Sequence Study

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SpeedyNarwhal/ag-news-transformer-sequence-study/blob/main/notebooks/ag_news_distilbert_study.ipynb)
![Python](https://img.shields.io/badge/Python-3-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C)
![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Transformers-DistilBERT-FFD21E)

How much input and how much of the model do you actually need to fine-tune a Transformer? This project fine-tunes a pretrained **DistilBERT** (`distilbert-base-uncased`) to classify [AG News](https://huggingface.co/datasets/fancyzhx/ag_news) articles into four topics (World, Sports, Business and Sci/Tech), then studies two efficiency questions:

1. **Maximum sequence length:** how does truncating inputs to 32, 64, 128 or 256 tokens affect accuracy and training time?
2. **Partial fine-tuning:** how does training only the classification head, or only the last two Transformer blocks, compare with updating all 67M parameters?

📄 **[Read the full report (PDF)](report/writeup.pdf)** · 📓 **[View the notebook](notebooks/ag_news_distilbert_study.ipynb)**

## Key results

| Model | Trainable parameters | Test accuracy |
|---|---:|---:|
| **DistilBERT, full fine-tuning** (baseline, 3 epochs) | 67.0M | **94.76%** |
| DistilBERT, last two blocks + head | 14.8M | 94.38% |
| DistilBERT, head only (frozen encoder) | 0.6M | 89.96% |

**Takeaway:** you don't need the longest input or the full model to get strong results. Going from 128 to 256 tokens adds only 0.02 points of validation accuracy, because 99% of articles already fit in 128 tokens. Fine-tuning just the last two Transformer blocks comes within 0.1 points of full fine-tuning on the test set, while training 1.8× faster and using less than half the extra GPU memory.

## Dataset and setup

- **AG News:** 127,600 news articles (title plus description) in 4 balanced classes.
- **Split:** the official 120k training set is split 90/10, stratified by label, into **108,000 train / 12,000 validation** (seed 2026). The official **7,600-article test set** is used only for final evaluation.
- **Tokenization:** DistilBERT's uncased WordPiece tokenizer. Inputs are truncated to a maximum length L<sub>max</sub> (128 by default) and padded dynamically per batch, with attention masks so the model ignores padding tokens.
- **Training:** AdamW (learning rate 2e-5, weight decay 0.05), batch size 16, mixed precision (fp16), and a fixed seed of 2026 across Python, NumPy and PyTorch.
- **Hardware:** Google Colab with a single T4 GPU for the baseline and the sequence-length study. The fine-tuning comparison ran on an H100 (40 GB MIG slice), so its times are not comparable with the T4 times.

## Experiments

### 1. Baseline: full fine-tuning

The model is `DistilBertForSequenceClassification` with a new 4-class head, 66,956,548 parameters in total. It was trained for 3 epochs, taking about 6.9 minutes per epoch on the T4.

| Metric | Value |
|---|---:|
| Final validation accuracy | 94.83% |
| **Test accuracy** | **94.76%** |
| Training time (T4, fp16) | 1,249 s (about 21 min) |

Training loss falls steadily from 0.22 to 0.09, but validation loss stays flat at about 0.17. This means the model starts to overfit slightly by epoch 3, even though validation accuracy keeps rising.

<p align="center">
  <img src="figures/baseline_learning_curves.png" width="85%" alt="Baseline training and validation loss, and validation accuracy over 3 epochs">
</p>

**Error analysis.** Four of the first five misclassified test articles confuse **Business** and **Sci/Tech**. These are stories about tech companies such as Google, Dell, Intel and Yahoo in a financial context, like IPOs, market exits or product delays, where either label is defensible. The fifth is an Olympics update labelled World that the model predicts as Sports. This suggests that much of the remaining error comes from ambiguous category boundaries rather than from the model missing the content.

### 2. Effect of maximum sequence length

Before training, we measured tokenized article lengths in the training set: the mean is 53 tokens, the median 51 and the maximum 379. We then fine-tuned a fresh model for one epoch at each L<sub>max</sub>, with everything else kept the same as the baseline.

| L<sub>max</sub> | Articles truncated | Validation accuracy | Epoch time (T4) |
|---:|---:|---:|---:|
| 32 | 94.20% | 93.00% | 321.6 s |
| 64 | 15.26% | 93.72% | 357.0 s |
| **128** | 0.79% | **94.11%** | 415.5 s |
| 256 | 0.05% | 94.13% | 427.4 s |

- **Short inputs cost accuracy.** At 32 tokens almost every article is cut off, and accuracy drops by 1.1 points compared with 128 tokens.
- **Returns diminish past 128.** Doubling to 256 tokens only affects the 0.8% of articles longer than 128 tokens. Accuracy rises by just 0.02 points while epoch time increases by about 3%.
- **Choose L<sub>max</sub> from the data.** The sequence length should be picked from the dataset's length distribution rather than the model's 512-token limit. For AG News, 128 tokens is the best trade-off among the values we tested.

<p align="center">
  <img src="figures/sequence_length_tradeoff.png" width="85%" alt="Validation accuracy and training time as a function of maximum sequence length">
</p>

### 3. How much of DistilBERT needs to be fine-tuned?

We compared three settings, each starting from fresh pretrained weights with the baseline recipe (L<sub>max</sub> = 128, 3 epochs, same data order). Frozen modules are kept in evaluation mode so that their dropout is off. Results are from the final epoch, which we chose as the reporting point before looking at test scores.

| Setting | Trainable parameters | Validation | Test | Time (H100) | Extra GPU memory |
|---|---:|---:|---:|---:|---:|
| Head only | 0.59M (0.9%) | 90.42% | 89.96% | 2.84 min | 371 MiB |
| **Last two blocks + head** | 14.8M (22%) | **94.62%** | 94.38% | 3.46 min | 574 MiB |
| Full fine-tuning | 67.0M (100%) | 94.40% | **94.46%** | 6.12 min | 1,311 MiB |

- **The head alone is not enough.** With a frozen encoder, accuracy drops to about 90%. Validation accuracy is still rising at epoch 3, so a higher learning rate or more epochs would likely help.
- **The last two blocks nearly match full fine-tuning.** This setting reaches 94.38% test accuracy against 94.46%, while training 1.77× faster and using less than half the extra GPU memory.
- **Time savings are smaller than parameter savings.** Freezing layers removes their gradients and optimizer state, but every batch still has to pass forward through the whole encoder.

<p align="center">
  <img src="figures/finetuning_accuracy_time.png" width="85%" alt="Final-epoch validation and test accuracy, and accuracy versus training time, for the three fine-tuning settings">
</p>

<p align="center">
  <img src="figures/finetuning_learning_curves.png" width="95%" alt="Training loss, validation loss and validation accuracy per epoch for the three fine-tuning settings">
</p>

## Running it

**In Colab (recommended):** click the badge at the top. Select a GPU runtime (*Runtime → Change runtime type → T4 GPU*), then choose *Run all*. The dataset and pretrained weights download automatically from the Hugging Face Hub.

**Locally:**

```bash
git clone https://github.com/SpeedyNarwhal/ag-news-transformer-sequence-study.git
cd ag-news-transformer-sequence-study
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebooks/ag_news_distilbert_study.ipynb
```

A CUDA GPU is required: training uses `torch.amp` mixed precision on CUDA. On a T4, running the full notebook takes roughly 1.5 hours. The AG News dataset and DistilBERT weights are cached in the Hugging Face cache directory (`~/.cache/huggingface` by default).

## Repository structure

```
├── notebooks/
│   └── ag_news_distilbert_study.ipynb   # All code and experiments, with saved outputs
├── report/
│   └── writeup.pdf                      # Full write-up with methodology and discussion
├── figures/                             # Plots used in this README
└── requirements.txt
```

## Team and contributions

This was a group project for McGill's COMP 551 course, completed in December 2026.

- **Laurier Lefebvre:** data loading and splitting; tokenization, padding and attention masks; sequence-length experiment; report writing.
- **Zi Feng Jamin Ng:** model setup; baseline fine-tuning; test evaluation and error analysis; report writing.
- **Henok Ademtew:** partial fine-tuning experiment; report writing and analysis.

## References

- V. Sanh, L. Debut, J. Chaumond, T. Wolf. *DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter.* 2019.
- X. Zhang, J. Zhao, Y. LeCun. *Character-level Convolutional Networks for Text Classification.* NeurIPS 2015. (AG News)
- J. Devlin, M.-W. Chang, K. Lee, K. Toutanova. *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.* NAACL 2019.
