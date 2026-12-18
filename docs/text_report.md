# Part C: Ticket Text Classification

## 1. Introduction

The objective of Part C is to classify Swiggy customer support tickets into six categories using Natural Language Processing (NLP) and Machine Learning.

The dataset contains 900 customer support tickets with six equally distributed categories.

## 2. Text Cleaning and Preprocessing

Two functions were implemented in `src/text.py`.

### clean_text()

The function performs the following operations:

1. Converts text to lowercase.
2. Removes URLs.
3. Removes order references.
4. Removes user mentions.
5. Removes hashtags.
6. Removes punctuation and digits.
7. Tokenizes text into words.

### preprocess()

Additional preprocessing steps:

1. Removes English stopwords using Scikit-learn's English stopword list.
2. Applies Porter Stemming using NLTK.

**Reason for choosing Porter Stemming:**

Porter Stemming reduces different forms of words to common root forms with minimal computational requirements. It is suitable for customer support routing because it helps group similar words.

### Five cleaning examples

| Original text | Cleaned text |
|---|---|
| I was promised a refund but nothing has come back to my account, very disappointed!!! | i was promised a refund but nothing has come back to my account very disappointed |
| GOT PANEER INSTEAD OF CHICKEN, WRONG ITEM DELIVERED, THIS IS URGENT | got paneer instead of chicken wrong item delivered this is urgent |
| CARD WAS CHARGED AND THE APP SAYS PAYMENT PENDING, THIS IS URGENT | card was charged and the app says payment pending this is urgent |
| incomplete order delivered, the raita is absent https://help.example.com/t/6474 | incomplete order delivered the raita is absent |
| order delayed by almost an hour, nobody is updating me, thanks | order delayed by almost an hour nobody is updating me thanks |

All 900 tickets passed the cleaning validation with zero cleaning errors.

## 3. Bag of Words and TF-IDF

Both Bag of Words and TF-IDF representations were generated using the preprocessed tickets.

| Metric | Bag of Words | TF-IDF |
|---|---:|---:|
| Vocabulary size | 170 | 170 |
| Matrix shape | (900, 170) | (900, 170) |
| Zero cells | 96.13% | 96.13% |

The matrices are sparse because each ticket contains only a small portion of the total vocabulary.

Bag of Words represents word frequencies, whereas TF-IDF assigns importance based on how frequently a word occurs in a document compared with the entire collection.

## 4. Manual TF-IDF Calculation

The manual TF-IDF function was implemented using the following formulas.

**Term Frequency (TF):**

TF = Number of occurrences of term / Total words in document

**Inverse Document Frequency (IDF):**

IDF = log(Total number of documents / Number of documents containing term)

**TF-IDF = TF × IDF**

### Example: First ticket, term = refund

Preprocessed first ticket:

`promis refund come account disappoint`

- Total words = 5
- Occurrences of refund = 1
- Total documents = 900
- Documents containing refund = 129

TF = 1/5 = 0.2

IDF = log(900/129) = 1.9426

TF-IDF = 0.2 × 1.9426

**Manual TF-IDF = 0.3885**

### Top five TF-IDF terms in the first ticket

| Term | TF-IDF score |
|---|---:|
| come | 0.5469 |
| promis | 0.4567 |
| account | 0.4330 |
| disappoint | 0.4243 |
| refund | 0.3532 |

The manual score differs from Scikit-learn's score because Scikit-learn uses smoothed IDF and L2 normalization by default.

## 5. Ticket Category Distribution

The dataset contains six equally distributed categories.

| Category | Tickets | Percentage |
|---|---:|---:|
| refund_status | 150 | 16.67% |
| wrong_or_missing_item | 150 | 16.67% |
| payment_failure | 150 | 16.67% |
| late_delivery | 150 | 16.67% |
| app_or_account | 150 | 16.67% |
| food_quality | 150 | 16.67% |
| **Total** | **900** | **100%** |

The dataset is balanced, reducing the risk of a classifier favouring one category simply because it has more training examples.

## 6. Train-Test Split

Both classifiers used the same stratified train-test split.

- Training data: 720 tickets (80%)
- Testing data: 180 tickets (20%)
- Random state: 42
- Each category has 120 training tickets and 30 testing tickets.

## 7. Classifier 1: TF-IDF and Logistic Regression

A Scikit-learn pipeline combining TF-IDF vectorization and Logistic Regression was implemented.

The vectorizer was fitted only on the training data to prevent data leakage.

### Classification results

| Category | Precision | Recall | F1-score |
|---|---:|---:|---:|
| app_or_account | 0.90 | 0.93 | 0.92 |
| food_quality | 1.00 | 0.93 | 0.97 |
| late_delivery | 0.94 | 0.97 | 0.95 |
| payment_failure | 0.94 | 1.00 | 0.97 |
| refund_status | 1.00 | 0.90 | 0.95 |
| wrong_or_missing_item | 0.94 | 0.97 | 0.95 |

Accuracy: **95.00%**

Macro-F1: **0.9500**

### Confusion Matrix

Rows represent actual categories and columns represent predicted categories.

| Actual / Predicted | App | Food | Late | Payment | Refund | Wrong/Missing |
|---|---:|---:|---:|---:|---:|---:|
| App | 28 | 0 | 1 | 1 | 0 | 0 |
| Food | 1 | 28 | 0 | 0 | 0 | 1 |
| Late | 1 | 0 | 29 | 0 | 0 | 0 |
| Payment | 0 | 0 | 0 | 30 | 0 | 0 |
| Refund | 1 | 0 | 0 | 1 | 27 | 1 |
| Wrong/Missing | 0 | 0 | 1 | 0 | 0 | 29 |

The fitted pipeline was saved as:

`models/ticket_tfidf_v1.pkl`

## 8. Sentence Embeddings

The `all-MiniLM-L6-v2` sentence-transformer model was used to convert customer tickets into numerical embeddings.

Lightly cleaned text was used without stemming.

Results:

- Number of tickets: 900
- Embedding dimensions: 384
- Embedding matrix shape: (900, 384)

The embeddings were saved as:

`data/processed/ticket_embeddings.npy`

## 9. Classifier 2: PyTorch Neural Network

A Multi-Layer Perceptron (MLP) was implemented using PyTorch.

### Network architecture

1. Input layer: 384 neurons
2. Hidden layer: 128 neurons with ReLU
3. Dropout: 0.3
4. Hidden layer: 64 neurons with ReLU
5. Output layer: 6 neurons

### Training configuration

| Parameter | Value |
|---|---|
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | CrossEntropyLoss |
| Epochs | 100 |
| Weight decay | 0.0001 |
| Dropout | 0.3 |
| Random state | 42 |

CrossEntropyLoss was used with raw logits and integer class labels.

Dropout and weight decay were included to reduce overfitting.

### Training loss

| Epoch | Training Loss |
|---:|---:|
| 10 | 1.7413 |
| 20 | 1.6105 |
| 30 | 1.3476 |
| 40 | 0.9834 |
| 50 | 0.6113 |
| 60 | 0.3613 |
| 70 | 0.2243 |
| 80 | 0.1507 |
| 90 | 0.1148 |
| 100 | 0.0897 |

The training loss decreased consistently, indicating that the network learned useful patterns from the training data.

The model achieved a high test Macro-F1 of 0.9778, suggesting good performance on unseen tickets. However, training loss alone cannot rule out overfitting because a separate training-versus-validation comparison was not performed.

### Classification results

| Category | Precision | Recall | F1-score |
|---|---:|---:|---:|
| app_or_account | 0.94 | 1.00 | 0.97 |
| food_quality | 1.00 | 0.97 | 0.98 |
| late_delivery | 1.00 | 0.97 | 0.98 |
| payment_failure | 1.00 | 1.00 | 1.00 |
| refund_status | 0.97 | 0.93 | 0.95 |
| wrong_or_missing_item | 0.97 | 1.00 | 0.98 |

Accuracy: **97.78%**

Macro-F1: **0.9778**

### Confusion Matrix

| Actual / Predicted | App | Food | Late | Payment | Refund | Wrong/Missing |
|---|---:|---:|---:|---:|---:|---:|
| App | 30 | 0 | 0 | 0 | 0 | 0 |
| Food | 0 | 29 | 0 | 0 | 1 | 0 |
| Late | 1 | 0 | 29 | 0 | 0 | 0 |
| Payment | 0 | 0 | 0 | 30 | 0 | 0 |
| Refund | 1 | 0 | 0 | 0 | 28 | 1 |
| Wrong/Missing | 0 | 0 | 0 | 0 | 0 | 30 |

The trained neural network was saved as:

`models/ticket_mlp_v1.pt`

The model was evaluated using `model.eval()` and `torch.no_grad()`.

## 10. Model Comparison

| Metric | Logistic Regression | PyTorch MLP |
|---|---:|---:|
| Accuracy | 95.00% | 97.78% |
| Macro-F1 | 0.9500 | 0.9778 |

The PyTorch MLP achieved a higher Macro-F1 score than Logistic Regression.

Therefore, the PyTorch MLP was selected as the final ticket classification model.

## 11. Error Analysis

The following examples illustrate classification errors.

| Ticket text (shortened) | Actual | Predicted | Model | Possible reason |
|---|---|---|---|---|
| Cancelled order, money not returned, wrong item packed | refund_status | wrong_or_missing_item | MLP and LR | Multiple complaints |
| Cancelled