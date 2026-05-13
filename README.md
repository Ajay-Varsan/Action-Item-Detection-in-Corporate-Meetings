# Meeting Action Item Classifier

A comparative NLP study that automatically detects **action items** in corporate meeting transcripts and extracts structured information — task, owner, and deadline — from each flagged sentence.

Four approaches are benchmarked from classical ML baselines up to a fine-tuned BERT transformer, with the goal of finding the best balance between accuracy and deployment practicality for real-world meeting assistant tools.

---

## What It Does

Given a raw meeting transcript like:

```
Alright everyone lets get started.
Bob can you finish the Q3 report by Wednesday.
The client seemed satisfied with the demo.
Carol please update the project timeline by end of day tomorrow.
```

The system outputs:

```
Turn  1 | not action item    (0.21) | Alright everyone lets get started.
Turn  2 | ACTION ITEM        (0.94) | Bob can you finish the Q3 report by Wednesday.
         | owner=Bob  deadline=Wednesday  task=finish the Q3 report
Turn  3 | not action item    (0.18) | The client seemed satisfied with the demo.
Turn  4 | ACTION ITEM        (0.91) | Carol please update the project timeline by end of day tomorrow.
         | owner=Carol  deadline=end of day tomorrow  task=update the project timeline

Summary: 2 action item(s) out of 4 utterances

---

## Models Compared

| Notebook | Approach | Embeddings | Classifier |
|---|---|---|---|
| `action_item_tfidf.ipynb` | TF-IDF + Logistic Regression | Sparse TF-IDF (unigrams + bigrams) | SGDClassifier |
| `action_item_word2vec.ipynb` | Word2Vec + MLP | 100-dim corpus-trained dense vectors | PyTorch MLP |
| `action_item_glove.ipynb` | GloVe + MLP | 100-dim pre-trained GloVe (6B tokens) | PyTorch MLP |
| `action_item_classifier5.ipynb` | Fine-tuned BERT | 768-dim contextual embeddings | BERT + classification head |

Each notebook is fully self-contained: it loads the cleaned dataset, trains, evaluates, and runs inference.

---

## Architecture: BERT Model (Best Performer)

```
Raw Meeting Paragraph
        │
        ▼
  Sentence Segmentation
        │
        ▼
  C-style Preprocessing          spaCy NER (on original text)
  (lowercase, strip punct)              │
        │                               │
        ▼                               ▼
  Context Window ([SEP] join)     PERSON / DATE extraction
        │
        ▼
  BERT Tokenizer (bert-base-uncased, max_len=64)
        │
        ▼
  BertForSequenceClassification
  (12-layer transformer + linear head → 2 classes)
        │
        ▼
  Softmax → Confidence Score
        │
  Threshold (0.75) → Label (0 or 1)
        │
        ▼
  If label=1: extract task, owner, deadline
```

### Key Design Decisions

**Class-weighted loss** — Meeting datasets are heavily imbalanced (few sentences are action items). CrossEntropyLoss with computed class weights prevents the model from predicting "not action item" for everything.

**Confidence thresholding (0.75)** — Rather than using argmax directly, predictions below 75% confidence are forced to class 0. This reduces false positives, which matter more than false negatives in a meeting assistant context.

**Context window with [SEP]** — Each utterance is fed to BERT along with the previous N turns, joined by [SEP] tokens. This gives the model conversational context — "Can you do that?" only makes sense as an action item if you know what "that" refers to.

**Two-pass extraction** — BERT classifies on cleaned/preprocessed text for consistency with training data, but spaCy NER runs on the original uncleaned sentence to preserve capitalisation needed for PERSON entity detection (e.g., "Bob" not "bob").

**AdamW + warmup scheduler** — Standard BERT fine-tuning setup. Learning rate warms up for 10% of steps then linearly decays, preventing large early updates from destroying pre-trained weights.

---

## Pipeline

```
Raw CSV (meeting transcripts)
        │
        ▼
C Preprocessor
(lowercase, strip punctuation, collapse spaces)
        │
        ▼
cleaned_dataset.csv
[speaker | clean_utterance | is_action_item | owner | deadline]
        │
        ├──► TF-IDF notebook
        ├──► Word2Vec notebook
        ├──► GloVe notebook
        └──► BERT notebook → best_bert_model/ → inference
```
## Setup & Usage

### Requirements

```bash
pip install transformers torch scikit-learn gensim spacy pandas numpy matplotlib
python -m spacy download en_core_web_sm
```

For the GloVe notebook, vectors are downloaded automatically on first run (~800MB):
```
glove.6B.100d.txt  — Stanford GloVe, trained on 6B Wikipedia tokens
```

### Running the Notebooks

Open any notebook in **Google Colab** (recommended — free GPU speeds up BERT training significantly) or Jupyter locally.

Run all cells in order. Each notebook is self-contained.

### Running Inference (BERT)

In `action_item_classifier5.ipynb`, scroll to the last cell and paste your meeting paragraph:

```python
paragraph = """
Your meeting transcript here.
Each sentence is one utterance.
Bob please send the report by Friday.
"""

results = process_meeting(paragraph.strip(), meeting_label='Meeting 1')
```

Results print to console and append to `output.txt`.

---

## Tech Stack

| Category | Tools |
|---|---|
| Language | Python 3 |
| Deep Learning | PyTorch, HuggingFace Transformers |
| Classical ML | scikit-learn (SGDClassifier, TF-IDF) |
| Word Embeddings | Gensim Word2Vec, Stanford GloVe |
| NER / Extraction | spaCy (en_core_web_sm) |
| Data | Pandas, NumPy |
| Visualization | Matplotlib |
| Preprocessing | Custom C preprocessor + Python replication |

---

## Key Concepts

**TF-IDF** scores words by how specific they are to a sentence vs. the whole corpus. Bigrams like "please send" and "finish by" are strong action-item signals captured with `ngram_range=(1,2)`.

**Word2Vec** (Skip-gram) trains dense 100-dim vectors on the meeting corpus itself by predicting surrounding words. Sentences are represented by mean-pooled word vectors.

**GloVe** uses pre-trained 100-dim vectors from 6 billion Wikipedia tokens, giving much better vocabulary coverage than corpus-trained Word2Vec on small datasets.

**BERT** (Bidirectional Encoder Representations from Transformers) processes the entire sentence bidirectionally, producing contextual embeddings where the same word gets different representations depending on surrounding words. Fine-tuned with a linear classification head on top of the [CLS] token output.

---

## Author

**Ajay Varsan**  
B.Tech — Artificial Intelligence and Data Science  
Shiv Nadar University, Chennai  
[LinkedIn](https://www.linkedin.com/in/ajay-varsan-2aa642287/)
