
# Tokenizer and Mini-GPT: English and Urdu

## Project Overview

This project implements a Byte Pair Encoding (BPE) tokenizer, causal multi-head self-attention, and a small GPT model using PyTorch.

The model is trained on an English-Urdu parallel corpus. The project evaluates tokenization efficiency, verifies attention correctness, trains a GPT model, and performs an ablation study to investigate the effect of changing the number of attention heads.

## Dataset

- Dataset: OPUS-100
- Hugging Face identifier: `Helsinki-NLP/opus-100`
- Language pair: English-Urdu (`en-ur`)
- Training subset: 50,000 parallel pairs
- Validation set: 2,000 parallel pairs

Dataset loading:

```python
from datasets import load_dataset

dataset = load_dataset("Helsinki-NLP/opus-100", "en-ur")
```

Check the dataset's licensing conditions before redistributing any dataset content.

## Task 1: BPE Tokenizer

A BPE tokenizer was implemented from scratch without using a tokenizer library for training, encoding, or decoding.

- Vocabulary size: 2,000
- Training examples: 100,000 sentences (English and Urdu)
- Reconstruction tests: 25
- Baseline comparison: GPT-2 tokenizer using `tiktoken`

### Tokenizer Comparison

| Metric | Custom BPE | GPT-2 |
|---|---:|---:|
| English tokens per sentence | 48.82 | 23.01 |
| Urdu tokens per sentence | 52.50 | 119.00 |
| Urdu/English token ratio | 1.0754 | 5.1722 |

## Task 2: Attention and GPT Blocks

A causal multi-head self-attention layer was implemented manually in PyTorch without using `nn.MultiheadAttention`.

The implementation was verified against PyTorch scaled dot-product attention on three input shapes. A future-token independence test was also performed.

### GPT Configuration

| Setting | Value |
|---|---:|
| Vocabulary size | 2,000 |
| Embedding size | 128 |
| Attention heads | 4 |
| Transformer layers | 2 |
| Context length | 128 |
| Dropout | 0.1 |
| Total parameters | 927,184 |

The manually calculated parameter count matched the PyTorch parameter count.

## Task 3: Pretraining and Generation

The GPT model was trained using:

- Optimizer: AdamW
- Learning rate: 0.0003
- Weight decay: 0.1
- Batch size: 32
- Training steps: 5,000
- Context length: 128
- Learning-rate schedule: cosine decay with warmup
- Warmup steps: 200

Final validation results:

- Validation loss: 3.1982
- Validation perplexity: 24.49

Text generation was evaluated at three checkpoints: 500, 2,500, and 5,000 training steps.

Both greedy decoding and sampled decoding were used. Sampled decoding used temperature 0.8 and top-k 40.

## Task 4: Ablation Study

The number of attention heads was changed while keeping the embedding size fixed at 128.

Two configurations were tested:

- 4 attention heads
- 8 attention heads

Each configuration was trained using two random seeds (42 and 123), with 5,000 training steps per run.

| Attention Heads | Seed 42 | Seed 123 | Mean Perplexity |
|---|---:|---:|---:|
| 4 | 24.3950 | 24.2310 | 24.3130 |
| 8 | 25.4881 | 24.9437 | 25.2159 |

The 4-head configuration achieved lower mean validation perplexity in this experiment.

## Project Files

The repository is intended to contain:

```text
tokenizer-mini-gpt-english-urdu/
│
├── LLM_Assignment_1_Tokenizer_MiniGPT.ipynb
├── requirements.txt
├── README.md
├── generation_samples.txt
├── gpt_checkpoint_5000.pt
│
├── checkpoints/
│   ├── gpt_checkpoint_500.pt
│   ├── gpt_checkpoint_2500.pt
│   ├── ablation_4_heads_seed_42.pt
│   ├── ablation_4_heads_seed_123.pt
│   ├── ablation_8_heads_seed_42.pt
│   └── ablation_8_heads_seed_123.pt
│
└── tests/
    └── test_attention.py
```

The file tree describes the intended repository organization. Add the test file after creating and verifying it.

## Reproducibility

The experiments were conducted in a Kaggle Notebook using a Tesla T4 GPU.

Environment used:

- Python: 3.13.16
- PyTorch: 2.11.0+cu130
- NumPy: 2.1.3
- Pandas: 2.3.3
- Matplotlib: 3.10.0
- Datasets: 4.8.5
- Tiktoken: 0.14.0

Random seeds 42 and 123 were used for the ablation experiments.

To reproduce the project:

1. Install the required packages from `requirements.txt`.
2. Load the OPUS-100 English-Urdu dataset.
3. Run the notebook cells in order.
4. Train the tokenizer and GPT model.
5. Run the attention verification tests.
6. Run the ablation experiments.

A CUDA-compatible PyTorch installation is recommended for GPU training.

## AI Use Note

AI assistance was used to support code debugging, explain implementation concepts, and help organize the experimental workflow and report. The code was executed and the reported experimental results were obtained from the actual notebook runs.

## Author

Faizan Ali.
