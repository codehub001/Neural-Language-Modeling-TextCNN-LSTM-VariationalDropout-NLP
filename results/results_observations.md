#### My answer for Section 3, question 4 (numbers from my run)

**Vocabulary size: 53,896.** This is 53,892 different words from the 40,000 training stories plus the 4 special tokens (`<PAD>`, `<UNK>`, `<BOS>`, `<EOS>`).

It is big because I split only on spaces: punctuation and capital letters stay attached, so "dog", "dog." and "Dog" are different entries.

Words that are not in this vocabulary become `<UNK>`: 0.36% of the validation tokens and 0.38% of the test tokens.


#### My results for 5.3 / 5.4 (numbers from my run)

| Model | Context k | Parameters | Train PPL | Valid PPL | Test PPL | Valid / Train |
|---|---|---|---|---|---|---|
| N-gram (k=2) | 2 | 20,815,752 | 40.44 | 54.08 | 54.79 | 1.34 |
| N-gram (k=4) | 4 | 20,881,288 | 32.14 | 45.09 | 45.67 | 1.40 |

**What I observed.** When I changed the context size from 2 to 4 words, the validation perplexity went **down** by 16.6% and the test perplexity went down by 16.7%. So the bigger context helped. The gap between validation and training perplexity became bigger: valid/train was 1.34 for k=2 and 1.40 for k=4. This means that k=4 fits the training data better than new data, which is a sign of more overfitting.

**Why.** With 4 words the model sees more of the sentence before the word it must predict, for example `upon a time` instead of only `a time`. This removes some doubt about the next word, and a smaller perplexity means less doubt.


#### My results for 6.4 / 6.6 (numbers from my run)

| Model | Parameters | Train PPL | Valid PPL | Test PPL | Valid / Train | Test / Valid |
|---|---|---|---|---|---|---|
| LSTM Baseline | 21,145,224 | 23.51 | 29.12 | 29.32 | 1.24 | 1.01 |
| LSTM + Word Dropout | 21,145,224 | 25.79 | 30.79 | 31.04 | 1.19 | 1.01 |
| LSTM + Variational Dropout | 21,145,224 | 25.99 | 30.30 | 30.50 | 1.17 | 1.01 |

**Does word dropout (p = 0.1) improve generalization?** **No, it did not help.** Validation perplexity changed by +5.7% and test perplexity by +5.8% compared with the baseline. The valid/train ratio is 1.19 (baseline: 1.24), so the gap between training and validation is smaller than for the baseline.

**Does variational dropout (p = 0.2, input and output) improve generalization?** **No, it did not help.** Validation perplexity changed by +4.1% and test perplexity by +4.0% compared with the baseline. The valid/train ratio is 1.17 (baseline: 1.24), so the gap between training and validation is smaller than for the baseline.

**Validation vs. test.** The best model on validation is **LSTM Baseline** and on test **LSTM Baseline**; the three models are in the same order on both sets. Test / valid is between 1.01 and 1.01, so the two sets give similar results.

**Why.** Dropout only helps when the model overfits (valid/train clearly bigger than 1). I trained only 4 epochs, so a small or no gain is normal.


#### My answers for Section 7 (numbers computed from the generated text)

| Model | Generated words | Stopped at EOS | Distinct-1 | Distinct-2 | Final loop | Special tokens generated |
|---|---|---|---|---|---|---|
| N-gram (k=2) | 50 | no (50-word limit) | 0.32 | 0.33 | 14 word(s) | 0 |
| N-gram (k=4) | 50 | no (50-word limit) | 0.70 | 0.88 | none | 0 |
| LSTM Baseline | 50 | no (50-word limit) | 0.70 | 0.94 | none | 0 |
| LSTM + Word Dropout | 50 | no (50-word limit) | 0.70 | 0.90 | none | 0 |
| LSTM + Variational Dropout | 50 | no (50-word limit) | 0.60 | 0.73 | none | 0 |

- **Q3 - Do they repeat words or phrases?** The n-gram models that ended in a loop: N-gram (k=2). The LSTM models that ended in a loop: none. The distinct-bigram ratio (1.00 means no repeated pair of words) is 0.60 on average for the n-gram models and 0.86 for the LSTM models. With greedy decoding the model always takes the most probable word. An n-gram model only looks at its last k words, so when the same k words appear again it must write the same next word again, and it is stuck in a loop. The LSTM has a hidden state that changes at every step, so it is not forced into a loop by one repeated window.
- **Q4 - How does the context size influence the text?** With k=2 the model wrote 50 words and the distinct-bigram ratio is 0.33 (it ends in a loop of 14 word(s)). With k=4 it wrote 50 words and the ratio is 0.88 (no loop at the end). A longer window makes an early loop less likely, but it still forgets everything older than k words.
- **Q5 - What is different between n-gram and LSTM?** Models that stopped by themselves with `<EOS>` before 50 words: n-gram none, LSTM none. The n-gram text is made of local k-word pieces, the LSTM text is based on a summary of the whole story so far.
- **Q1 and Q2 - Grammar and coherence:**

Automatic reading from simple counts (not a human opinion):

- **N-gram (k=2)**: 8 sentences; 8 start with a capital letter; 7 end with . ! or ?; 4 repeated sentence(s); 0 doubled word(s); topic overlap between neighbouring sentences 0.00.
- **N-gram (k=4)**: 4 sentences; 4 start with a capital letter; 3 end with . ! or ?; 0 repeated sentence(s); 0 doubled word(s); topic overlap between neighbouring sentences 0.04.
- **LSTM Baseline**: 5 sentences; 5 start with a capital letter; 4 end with . ! or ?; 0 repeated sentence(s); 0 doubled word(s); topic overlap between neighbouring sentences 0.05.
- **LSTM + Word Dropout**: 5 sentences; 5 start with a capital letter; 4 end with . ! or ?; 0 repeated sentence(s); 0 doubled word(s); topic overlap between neighbouring sentences 0.11.
- **LSTM + Variational Dropout**: 5 sentences; 5 start with a capital letter; 4 end with . ! or ?; 0 repeated sentence(s); 0 doubled word(s); topic overlap between neighbouring sentences 0.24.

Grammar: the form of the sentences looks right in all models (capital letters and full stops are mostly correct), because these patterns are very frequent. Coherence: N-gram (k=2) repeats whole sentences the most, which means it loses the thread. LSTM + Variational Dropout keeps the most words from one different sentence to the next, so it stays on the same topic best. These counts cannot check the meaning, so I also read the printed stories above.


#### My answers for 8.3 / 8.4 / 8.5 (numbers from my run)

**8.3 Hyperparameters - which one changed the result most?** This table shows how much the validation perplexity changed (a minus sign is better). I tested many settings with short runs (2 epochs; for the LSTM only 20,000 training stories and 1,000 validation stories), so I only compare numbers that come from the same source.

| Factor | Comparison | Change in Valid PPL | Source |
|---|---|---|---|
| Smaller Capacity (E=64, H=128) | vs. reference LSTM test run | +60.0% | LSTM test run |
| Model type: LSTM Baseline vs. N-gram (k=4) | full runs | -35.4% | Table 1 |
| Higher LR (lr=3e-3) | vs. reference LSTM test run | -34.8% | LSTM test run |
| Larger Hidden (H=512) | vs. reference LSTM test run | -26.4% | LSTM test run |
| Variational Dropout p=0.4 | vs. reference LSTM test run | +24.8% | LSTM test run |
| Word Dropout p=0.3 | vs. reference LSTM test run | +21.3% | LSTM test run |
| Smaller Batch (B=16) | vs. reference LSTM test run | -17.0% | LSTM test run |
| Context size k=4 vs k=2 | full N-gram runs | -16.6% | Table 1 |
| Smaller Capacity (E=64, H=128) | vs. reference N-gram k=2 test run | +12.6% | N-gram k=2 test run |
| LSTM + Word Dropout vs. baseline | full LSTM runs | +5.7% | Table 1 |
| LSTM + Variational Dropout vs. baseline | full LSTM runs | +4.1% | Table 1 |
| Larger Batch (B=4096) | vs. reference N-gram k=2 test run | +1.2% | N-gram k=2 test run |
| Higher LR (lr=3e-3) | vs. reference N-gram k=2 test run | -0.9% | N-gram k=2 test run |

The biggest change in this table is **Smaller Capacity (E=64, H=128)** (+60.0%, from LSTM test run). Among the short test runs, the biggest change for the n-gram model is Smaller Capacity (E=64, H=128) (+12.6%) and for the LSTM Smaller Capacity (E=64, H=128) (+60.0%).

**8.4 Performance (train, validation, test).**

| Model | Train PPL | Valid PPL | Test PPL | Valid / Train |
|---|---|---|---|---|
| N-gram (k=2) | 40.44 | 54.08 | 54.79 | 1.34 |
| N-gram (k=4) | 32.14 | 45.09 | 45.67 | 1.40 |
| LSTM Baseline | 23.51 | 29.12 | 29.32 | 1.24 |
| LSTM + Word Dropout | 25.79 | 30.79 | 31.04 | 1.19 |
| LSTM + Variational Dropout | 25.99 | 30.30 | 30.50 | 1.17 |

The lowest test perplexity is obtained by **LSTM Baseline**. The best LSTM (LSTM Baseline, test PPL 29.32) is 35.8% better than the best n-gram model (N-gram (k=4), test PPL 45.67). I think this is because the LSTM can use the whole story so far, and the n-gram model only the last k words.

**8.5 Computational cost.**

| Model | Parameters | Preprocessing (s) | Avg s / epoch | Total training (s) | Test evaluation (s) |
|---|---|---|---|---|---|
| N-gram (k=2) | 20,815,752 | 13.7 | 221.2 | 689.9 | 8.8 |
| N-gram (k=4) | 20,881,288 | 12.0 | 223.4 | 696.5 | 8.9 |
| LSTM Baseline | 21,145,224 | 9.6 | 261.3 | 1093.9 | 12.4 |
| LSTM + Word Dropout | 21,145,224 | 9.6 | 261.3 | 1094.0 | 12.4 |
| LSTM + Variational Dropout | 21,145,224 | 9.6 | 260.4 | 1090.6 | 12.4 |

Preprocessing took 13.7s for N-gram k=2, 12.0s for k=4 and 9.6s for the LSTM. One LSTM epoch took 1.2 times longer than one epoch of N-gram (k=4). I think this is because the LSTM has to go through the story one word after the other, so the GPU cannot do all the time steps at the same time. Evaluating on the test set took 1.4 times longer for the baseline LSTM than for N-gram (k=4).


