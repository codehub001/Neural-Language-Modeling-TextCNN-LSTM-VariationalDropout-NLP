<div align="center">

<img src="docs/assets/paris_saclay_logo.svg" alt="Université Paris-Saclay" width="240" />

# Neural Language Modeling, Multi-Kernel TextCNN & Distributed Word Representations

**From Multi-Label Biomedical Text Classification (`LitCovid`) and Autoregressive Sequence Modeling (`TinyStories`) to Log-Linear Distributional Semantics (`Word2Vec`)**

**Université Paris-Saclay · Master 2 Data & Knowledge Engineering / AI (DKAI) · Deep Learning for NLP**  
**Md Modassir Ali · Supervised by Prof. Nona Naderi (Université Paris-Saclay)**

[![Université Paris-Saclay](https://img.shields.io/badge/Universit%C3%A9%20Paris--Saclay-M2%20DKAI-63003C?style=for-the-badge)](https://www.universite-paris-saclay.fr/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](notebooks/02_neural_ngram_lstm_tinystories.ipynb)
[![TinyStories](https://img.shields.io/badge/TinyStories-53.9k%20Vocab-10B981?style=for-the-badge)](results/table1_perplexity.csv)
[![LitCovid](https://img.shields.io/badge/LitCovid-BioCreative%20VII-2563EB?style=for-the-badge)](notebooks/01_biomedical_text_classification_litcovid.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

[📄 Technical Report (PDF)](docs/papers/Report_Neural_Language_Modeling.pdf) · [🎞️ Interactive Word2Vec Presentation](docs/presentation.html) · [📑 Mikolov et al. (2013) Reference](docs/papers/Mikolov_2013_Word2Vec_Reference.pdf) · [📊 Empirical Results](#-empirical-results--ablation-studies)

</div>

---

## 📌 Research Overview

This repository consolidates a three-milestone **Deep Learning for Natural Language Processing (DL4NLP)** research portfolio completed at **Université Paris-Saclay (M2 DKAI)** under **Prof. Nona Naderi**. It spans three foundational pillars of modern neural NLP:

1. **Milestone 1 — Multi-Label Biomedical Text Classification (`LitCovid` / BioCreative VII):** Comparing mean-pooled **CBOW Embedding** classifiers against **Multi-Kernel 1D TextCNN** architectures (`kernel_sizes = [2, 3, 5]`) under `BCEWithLogitsLoss` across 7 biomedical topics (`24,960` train / `6,239` dev).
2. **Milestone 2 — Neural N-gram (MLP) vs. Autoregressive LSTM Language Modeling (`TinyStories`):** Quantitative and qualitative evaluation of fixed-context ($k \in \{2, 4\}$) vs. recurrent sequence models (`53,896`-token vocabulary, `40k/5k/5k` splits), investigating **Word Dropout** and **Variational Dropout** (Gal & Ghahramani, 2016) with full hyperparameter ablations and greedy decoding.
3. **Milestone 3 — Distributed Word Representations & Linear Compositionality (`Mikolov et al., 2013`):** Complexity-theoretic and geometric analysis of **NNLM**, **RNNLM**, **CBOW**, and **Skip-gram** with Huffman Hierarchical Softmax and vector-offset semantic/syntactic compositionality.

---

## 👤 Author & Academic Supervision

- **Author:** **Md Modassir Ali** — Master 2 DKAI, Université Paris-Saclay
- **Professor / Course Director:** **Prof. Nona Naderi** — Deep Learning for NLP, Université Paris-Saclay

---

## 🧮 Mathematical & Architectural Formulations

### Milestone 1: Multi-Label Biomedical Classification (`LitCovid`)
Given an article sequence $x = (w_1, \dots, w_L)$ ($L \le 500$) and binary target vector $y \in \{0, 1\}^7$, each label is modeled as an independent Bernoulli logit $z_c$ optimized via numerically stable **Binary Cross-Entropy with Logits**:

$$\mathcal{L}_{\text{BCE}}(z, y) = -\sum_{c=1}^{7} \Big[ y_c \log \sigma(z_c) + (1 - y_c)\log\big(1 - \sigma(z_c)\big) \Big]$$

- **CBOW Classifier:** Mean-pools non-padding embeddings $\bar{e} = \frac{1}{|x|}\sum_{t=1}^{L} E[w_t] \in \mathbb{R}^{D}$ followed by a ReLU hidden projection and linear head.
- **Multi-Kernel TextCNN:** Applies parallel 1D convolutions $c_i^{(k)} = \text{ReLU}(W_k * E[x_{i:i+k-1}] + b_k)$ for $k \in \{2, 3, 5\}$ (`100` filters each), followed by global max-over-time pooling $\hat{c}^{(k)} = \max_i c_i^{(k)}$ and concatenation $\in \mathbb{R}^{300}$.

---

### Milestone 2: Autoregressive Language Modeling & Variational Dropout (`TinyStories`)

#### 1. Perplexity & Masked Sequence Objective
Language models are evaluated over the concatenated corpus (excluding `<PAD>`, with dropout disabled) via corpus-level **Perplexity**:

$$\text{PPL} = \exp\left( -\frac{1}{N} \sum_{i=1}^{N} \log P_\theta(w_i \mid w_{<i}) \right)$$

During training, variable-length stories in a minibatch $(B, T)$ are padded with `<PAD>` and masked via `nn.CrossEntropyLoss(ignore_index=pad_id)` over flattened logits $(B \cdot T, |V|)$.

#### 2. Neural N-gram (MLP) vs. Autoregressive LSTM
- **Neural N-gram ($k \in \{2, 4\}$):** Concatenates $k$ context embeddings $e(w_{t-k:t-1}) \in \mathbb{R}^{k \cdot E}$ ($E=128$) $\to$ Linear + ReLU ($H=256$) $\to$ $|V|=53{,}896$ logits. Bounded Markov horizon: cannot condition on tokens older than $k$.
- **Autoregressive LSTM:** Processes full story $(B, T, E) \xrightarrow{\text{LSTM}} (B, T, H) \xrightarrow{\text{Linear}} (B, T, |V|)$, maintaining unbounded recurrent state $(h_t, c_t)$ across the entire narrative.

#### 3. Regularization: Word Dropout vs. Variational Dropout (Gal & Ghahramani, 2016)
- **Word Dropout ($p = 0.1$):** Stochastic input token corruption $w_t \mapsto \text{<UNK>}$ with probability $p$ during training (preserving `<PAD>`, `<BOS>`, `<EOS>`, and targets).
- **Variational Dropout ($p = 0.2$):** Rather than resampling i.i.d. noise per step, samples **one binary mask per sequence** $m \sim \text{Bernoulli}(1-p)/(1-p)$ shared across all time steps $t \in \{1, \dots, T\}$ at both the LSTM input and output:
  $$\tilde{e}_t = m_{\text{in}} \odot e_t, \qquad \tilde{h}_t = m_{\text{out}} \odot h_t$$

---

### Milestone 3: Computational Complexity of Distributed Word Representations (`Mikolov et al., 2013`)

For $E$ epochs, corpus size $T$, vocabulary $|V|$, embedding dimension $D$, hidden size $H$, and context window $C$, training cost scales as $O = E \times T \times Q$:

| Architecture | Per-Example Complexity $Q$ (with Hierarchical Softmax) | Key Bottleneck |
| :--- | :--- | :--- |
| **NNLM** (Bengio et al.) | $N \times D + N \times D \times H + H \times \log_2(V)$ | Non-linear hidden layer $N \times D \times H$ |
| **RNNLM** (Mikolov et al.) | $H \times H + H \times \log_2(V)$ | Recurrent matrix $H \times H$ |
| **CBOW** (Log-Linear) | $N \times D + D \times \log_2(V)$ | Eliminates hidden layer; averages context |
| **Skip-gram** (Log-Linear) | $C \times \big(D + D \times \log_2(V)\big)$ | Predicts surrounding words; excels on semantic analogies |

Vector-offset compositionality enables linear analogical reasoning: $\vec{x} = \vec{v}(\text{"biggest"}) - \vec{v}(\text{"big"}) + \vec{v}(\text{"small"}) \approx \vec{v}(\text{"smallest"})$.

---

## 🏗️ System Architecture (HLD & LLD)

```mermaid
flowchart TB
    subgraph M1["Milestone 1: Biomedical Multi-Label Classification (LitCovid)"]
        D1["LitCovid_BioCreative<br/>(24,960 Train / 6,239 Dev, 7 Topics)"]
        CBOW_C["CBOW Classifier<br/>(Mean Pool + ReLU)"]
        CNN_C["Multi-Kernel TextCNN<br/>(k=2,3,5 + MaxPool)"]
        D1 --> CBOW_C & CNN_C --> EVAL1["BCEWithLogitsLoss<br/>Micro-F1 / Macro-F1"]
    end

    subgraph M2["Milestone 2: Neural Language Modeling (TinyStories)"]
        D2["TinyStories (40k / 5k / 5k)<br/>|V| = 53,896, seed=42"]
        NG["Neural N-gram MLP<br/>(k=2, k=4)"]
        LSTM["Autoregressive LSTM<br/>(Baseline, Word Drop, Var Drop)"]
        D2 --> NG & LSTM --> EVAL2["Corpus Perplexity + Ablations<br/>+ Greedy Decoding (50 tokens)"]
    end

    subgraph M3["Milestone 3: Distributional Semantics (Word2Vec)"]
        W2V["Mikolov et al. (2013)<br/>CBOW & Skip-gram + Huffman HS"]
        PRES["Interactive HTML Presentation<br/>(docs/presentation.html)"]
        W2V --> PRES
    end
```

---

## 📊 Empirical Results & Ablation Studies (`TinyStories`)

### 1. Main Model Comparison (`results/table1_perplexity.csv` & `results/table2_cost.csv`)

| Model | Parameters | Train PPL | Valid PPL | Test PPL | Valid / Train | Time / Epoch (s) | Total Train (s) |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| **N-gram ($k=2$)** | 20,815,752 | 40.44 | 54.08 | 54.79 | 1.34 | 221.2 | 689.9 |
| **N-gram ($k=4$)** | 20,881,288 | 32.14 | 45.09 | 45.67 | 1.40 | 223.4 | 696.5 |
| **LSTM Baseline** | 21,145,224 | 23.51 | **29.12** | **29.32** | 1.24 | 261.3 | 1093.9 |
| **LSTM + Word Dropout ($p=0.1$)** | 21,145,224 | 25.79 | 30.79 | 31.04 | 1.19 | 261.3 | 1094.0 |
| **LSTM + Variational Dropout ($p=0.2$)** | 21,145,224 | 25.99 | 30.30 | 30.50 | **1.17** | 260.4 | 1090.6 |

- **35.8% Perplexity Reduction:** `LSTM Baseline` (**29.32** test PPL) outperforms the best N-gram model ($k=4$, **45.67**) by **35.8%**, confirming the value of unbounded recurrent context.
- **Context Window Scaling:** Increasing N-gram context $k=2 \to k=4$ reduces test PPL by **16.7%** (54.79 $\to$ 45.67).
- **Regularization Diagnosis:** Both dropout variants narrowed the `Valid/Train` generalization ratio (`1.17–1.19` vs. `1.24`), but increased test PPL (+4.0% to +5.8%) because the 4-epoch LSTM was still under-trained (`Valid PPL` falling `58.13 → 38.36 → 32.02 → 29.12`).

### 2. Hyperparameter Ablations (`results/table3_ngram_hyperparameters.csv` & `table3b_lstm_hyperparameters.csv`)

- **LSTM Short-Run Ablations (2 epochs, 20k stories, ref `60.42`):**
  - Higher LR (`lr=3e-3`): **`39.37` PPL (-34.8%)**
  - Larger Hidden (`H=512`): **`44.45` PPL (-26.4%)**
  - Smaller Batch (`B=16`): **`50.14` PPL (-17.0%)**
  - Smaller Capacity (`E=64, H=128`): `96.70` PPL (+60.0%)
- **Qualitative Greedy Generation (`results/generated_samples.txt`):** N-gram ($k=2$) enters a 14-word deterministic repetition loop, whereas all LSTM variants maintain narrative and entity coherence (*"Lily"*, *"big red ball"*).

---

## 📂 Repository Structure

```text
.
├── .github/workflows/          # Automated notebook/CSV CI & GitHub Pages deployment
├── docs/
│   ├── index.html              # GitHub Pages research portfolio landing page
│   ├── presentation.html       # Interactive Word2Vec (Mikolov et al., 2013) presentation
│   ├── assets/                 # Official Université Paris-Saclay SVG logo
│   └── papers/                 # Technical Report, Lab 1 & Lab 2 briefs, Mikolov (2013) PDF
├── notebooks/
│   ├── 01_biomedical_text_classification_litcovid.ipynb
│   └── 02_neural_ngram_lstm_tinystories.ipynb
├── results/                    # Full CSV/JSON/Markdown logs & generated text samples
├── requirements.txt            # PyTorch, datasets, scikit-learn, matplotlib, jupyter
└── LICENSE                     # MIT License
```

---

## ⚙️ Setup & Reproducibility

```bash
git clone https://github.com/codehub001/Neural-Language-Modeling-TextCNN-LSTM-VariationalDropout-NLP.git
cd Neural-Language-Modeling-TextCNN-LSTM-VariationalDropout-NLP

python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt

jupyter notebook notebooks/
```

---

## 📚 References

1. **Mikolov, T., Chen, K., Corrado, G., & Dean, J. (2013).** *Efficient Estimation of Word Representations in Vector Space.* arXiv:1301.3781.
2. **Gal, Y., & Ghahramani, Z. (2016).** *A Theoretically Grounded Application of Dropout in Recurrent Neural Networks.* NeurIPS 2016.
3. **Eldan, R., & Li, Y. (2023).** *TinyStories: How Small Can Language Models Be and Still Speak Coherent English?* arXiv:2305.07759.
4. **LitCovid BioCreative VII Dataset:** `https://huggingface.co/datasets/KushT/LitCovid_BioCreative`
