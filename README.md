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

[📄 Technical Report (PDF)](docs/papers/Report_Neural_Language_Modeling.pdf) · [📑 Survey Paper (Mikolov et al., 2013)](docs/papers/Survey_Paper_Mikolov_2013_Word2Vec.pdf) · [🎞️ Interactive Presentation](docs/presentation.html) · [📊 Empirical Results](#-empirical-results--ablation-studies) · [⚠️ Challenges & Failure Modes](#️-challenges-failure-modes--phd-level-analysis)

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

### Milestone 1: Multi-Label Biomedical Classification (`LitCovid_BioCreative`)
Given an article sequence $x = (w_1, \dots, w_L)$ ($L \le 500$) and binary target vector $y \in \{0, 1\}^7$, each label is modeled as an independent Bernoulli logit $z_c$ optimized via numerically stable **Binary Cross-Entropy with Logits**:

$$\mathcal{L}_{\text{BCE}}(z, y) = -\sum_{c=1}^{7} \Big[ y_c \log \sigma(z_c) + (1 - y_c)\log\big(1 - \sigma(z_c)\big) \Big]$$

- **Dataset Statistics & Imbalance (`24,960` train / `6,239` dev):** `32.6%` (`8,133` articles) carry $\ge 2$ labels (avg `1.37` labels/article). The dataset exhibits a **17.2× class imbalance** between `Prevention` (`11,102`, `44.5%`) and `Epidemic Forecasting` (`645`, `2.6%`), with only `19.6%` positive cells overall—creating an **80.4% accuracy trap** for degenerate all-zero predictors.
- **CBOW Classifier:** Mean-pools non-padding embeddings $\bar{e} = \frac{1}{|x|}\sum_{t=1}^{L} E[w_t] \in \mathbb{R}^{D}$ followed by a ReLU hidden projection and linear head.
- **Multi-Kernel TextCNN:** Applies parallel 1D convolutions $c_i^{(k)} = \text{ReLU}(W_k * E[x_{i:i+k-1}] + b_k)$ for $k \in \{2, 3, 5\}$ (`100` filters each), followed by global max-over-time pooling $\hat{c}^{(k)} = \max_i c_i^{(k)}$ and concatenation $\in \mathbb{R}^{300}$.
- **Multi-Label Evaluation:**
  $$\text{Micro-}F_1 = \frac{2\sum_c \text{TP}_c}{2\sum_c \text{TP}_c + \sum_c \text{FP}_c + \sum_c \text{FN}_c}, \qquad \text{Macro-}F_1 = \frac{1}{7}\sum_{c=1}^{7} F_1^{(c)}$$

---

### Milestone 2: Autoregressive Language Modeling & Variational Dropout (`TinyStories`)

#### 1. Perplexity & Masked Sequence Objective
Language models are evaluated over the concatenated corpus (excluding `<PAD>`, with dropout disabled) via corpus-level **Perplexity**:

$$\text{PPL} = \exp\left( -\frac{1}{N} \sum_{i=1}^{N} \log P_\theta(w_i \mid w_{<i}) \right)$$

During training, variable-length stories in a minibatch $(B, T)$ are padded with `<PAD>` and masked via `nn.CrossEntropyLoss(ignore_index=pad_id)` over flattened logits $(B \cdot T, |V|)$.

#### 2. Neural N-gram (MLP) vs. Autoregressive LSTM Gate Equations
- **Neural N-gram ($k \in \{2, 4\}$):** Concatenates $k$ context embeddings $e(w_{t-k:t-1}) \in \mathbb{R}^{k \cdot E}$ ($E=128$) $\to$ Linear + ReLU ($H=256$) $\to$ $|V|=53{,}896$ logits. Bounded Markov horizon: $P(w_t \mid w_{<t}) \approx P(w_t \mid w_{t-k:t-1})$.
- **Autoregressive LSTM:** Updates cell memory $c_t$ and hidden state $h_t$ across the full story $(B, T, E)$ via gated recurrences:
  $$\begin{aligned}
  f_t &= \sigma(W_f e_t + U_f h_{t-1} + b_f), & i_t &= \sigma(W_i e_t + U_i h_{t-1} + b_i) \\
  \tilde{c}_t &= \tanh(W_c e_t + U_c h_{t-1} + b_c), & c_t &= f_t \odot c_{t-1} + i_t \odot \tilde{c}_t \\
  o_t &= \sigma(W_o e_t + U_o h_{t-1} + b_o), & h_t &= o_t \odot \tanh(c_t)
  \end{aligned}$$

#### 3. Regularization: Word Dropout vs. Variational Dropout (Gal & Ghahramani, 2016)
- **Word Dropout ($p = 0.1$):** Stochastic input token corruption $w_t \mapsto \text{<UNK>}$ with probability $p$ during training (preserving `<PAD>`, `<BOS>`, `<EOS>`, and targets).
- **Variational Dropout ($p = 0.2$):** Rather than resampling i.i.d. noise per step, samples **one binary mask per sequence** $m \sim \text{Bernoulli}(1-p)/(1-p)$ shared across all time steps $t \in \{1, \dots, T\}$ at both the LSTM input and output:
  $$\tilde{e}_t = m_{\text{in}} \odot e_t, \qquad \tilde{h}_t = m_{\text{out}} \odot h_t$$

---

### Milestone 3: Survey Paper — Computational Complexity & Scaling (`Mikolov et al., 2013`)

Analyzed in depth in our [Survey Paper](docs/papers/Survey_Paper_Mikolov_2013_Word2Vec.pdf) and [Interactive Presentation](docs/presentation.html): for $E$ epochs, corpus size $T$, vocabulary $|V|$, embedding dimension $D$, hidden size $H$, and context window $C$, training cost scales as $O = E \times T \times Q$:

| Architecture | Per-Example Complexity $Q$ (Huffman Hierarchical Softmax) | Key Computational Bottleneck & Empirical Result |
| :--- | :--- | :--- |
| **NNLM** (Bengio et al.) | $N \times D + N \times D \times H + H \times \log_2(V)$ | Non-linear hidden layer $N \times D \times H$ (`50.8%` total at 6B words, `14 × 180` CPU-days) |
| **RNNLM** (Mikolov et al.) | $H \times H + H \times \log_2(V)$ | Recurrent matrix $H \times H$ (`24.6%` at 320M words, 8 weeks single CPU) |
| **CBOW** (Log-Linear) | $N \times D + D \times \log_2(V)$ | Eliminates hidden layer; averages context (`63.7%` total at 6B words, `2 × 140` CPU-days) |
| **Skip-gram** (Log-Linear) | $C \times \big(D + D \times \log_2(V)\big)$ | Predicts surrounding words (`65.6%` total at 6B words; `58.9%` on MS Sentence Completion with RNNLM) |

- **Distributed Systems Engineering (`DistBelief`):** Trained on **Google News (6B tokens, 1M vocab)** across `50–100` model replicas using asynchronous mini-batch SGD with **Adagrad**, plus **LDC corpora (320M tokens, 82k vocab)**.
- **Vector-Offset Compositionality:** Evaluated on `8,869` semantic + `10,675` syntactic analogy questions ($\vec{x} = \vec{v}(\text{"biggest"}) - \vec{v}(\text{"big"}) + \vec{v}(\text{"small"}) \approx \vec{v}(\text{"smallest"})$), demonstrating that scaling $D$ without proportionally scaling corpus size $T$ yields diminishing returns.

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

## ⚠️ Challenges, Failure Modes & PhD-Level Analysis

1. **Compute-Budget & Subsampling Constraints:** Due to training-time limits on `TinyStories`, Milestone 2 used `40%` of the planned training split (`40,000 / 100,000` stories, `7,015,341` n-gram windows) with a single seed (`42`), while Google News `6B` in the survey paper required distributed `DistBelief` clusters (`50–100` replicas).
2. **The Under-Trained Regularization Paradox:** Both Word Dropout (`+5.8%` test PPL) and Variational Dropout (`+4.0%` test PPL) degraded absolute perplexity despite tightening the `Valid/Train` ratio (`1.17` vs. `1.24`). Because the 4-epoch LSTM was still under-trained (validation PPL dropping monotonically `58.13 → 38.36 → 32.02 → 29.12`, and `lr=3e-3` reaching `39.37` in 2 epochs), injecting noise slowed optimization rather than preventing overfitting.
3. **Greedy Decoding Degeneration & `<EOS>` Failure:** Under $w_t = \arg\max_w P(w \mid w_{<t})$, N-gram ($k=2$) locks into a deterministic 14-word cycle as soon as a 2-gram repeats, and **0/5 models** emitted `<EOS>` within 50 tokens—motivating temperature/nucleus sampling and length-penalized decoding.
4. **Multi-Label Class Imbalance & Threshold Sensitivity (`LitCovid`):** With a **17.2×** label skew and `19.6%` positive density, global `0.5` thresholding favors high-frequency classes (`Prevention`) while hurting Macro-F1 on rare classes (`Epidemic Forecasting`), requiring per-label threshold calibration or `pos_weight` scaling in `BCEWithLogitsLoss`.
5. **Static Embedding & Morphology Blindness (`Word2Vec`):** Static embeddings assign a single vector per surface form (conflating polysemous senses), ignore subword morphology (so exact-match analogy treats valid synonyms as errors), and hit diminishing returns unless dimensionality $D$ and corpus size $T$ scale jointly.

---

## 🔮 PhD-Level Open Research Directions

- **Contextualized & Subword Representations:** Replacing static word dictionaries (`53,896` tokens) and Word2Vec lookup tables with BPE/WordPiece tokenizers and Transformer self-attention (`O(T^2)` global context) or BioBERT for biomedical multi-label classification.
- **Calibrated Multi-Label Decision Boundaries:** Learning per-class thresholds $\tau_c^*$ on the development set and asymmetric/focal losses for long-tail biomedical topics.
- **Compute-Optimal Scaling Laws:** Extending TinyStories beyond 4 epochs with cosine-annealed learning rates (`lr=3e-3` warmup) to locate the exact crossover point where Variational Dropout improves test generalization.

---

## 📂 Repository Structure

```text
.
├── .github/workflows/          # Automated notebook/CSV CI & GitHub Pages deployment
├── docs/
│   ├── index.html              # GitHub Pages research portfolio landing page
│   ├── presentation.html       # Interactive Word2Vec (Mikolov et al., 2013) presentation
│   ├── assets/                 # Official Université Paris-Saclay SVG logo
│   └── papers/                 # Technical Report, Survey Paper (Mikolov 2013), Lab 1 & Lab 2 briefs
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

## 📚 Data Provenance & References

### Datasets
- **Google News Corpus (Survey Paper):** `6B` tokens, vocabulary capped at `1M` most frequent words (plus LDC corpora `320M` words, `82k` vocabulary).
- **TinyStories (`roneneldan/TinyStories`):** `40,000` train / `5,000` valid / `5,000` test stories (`seed=42`, `53,896` vocabulary).
- **LitCovid BioCreative VII (`KushT/LitCovid_BioCreative`):** `24,960` train / `6,239` dev biomedical articles across 7 multi-label topics.

### References
1. **Mikolov, T., Chen, K., Corrado, G., & Dean, J. (2013).** *Efficient Estimation of Word Representations in Vector Space.* arXiv:1301.3781 ([Survey Paper PDF](docs/papers/Survey_Paper_Mikolov_2013_Word2Vec.pdf)).
2. **Gal, Y., & Ghahramani, Z. (2016).** *A Theoretically Grounded Application of Dropout in Recurrent Neural Networks.* NeurIPS 2016.
3. **Eldan, R., & Li, Y. (2023).** *TinyStories: How Small Can Language Models Be and Still Speak Coherent English?* arXiv:2305.07759.
4. **LitCovid BioCreative VII Dataset:** `https://huggingface.co/datasets/KushT/LitCovid_BioCreative`
