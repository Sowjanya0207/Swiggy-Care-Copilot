import pandas as pd
import re
from src.text import clean_text, preprocess
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

tickets = pd.read_csv("data/raw/tickets.csv")

tickets["cleaned"] = tickets["ticket_text"].apply(clean_text)
tickets["processed"] = tickets["ticket_text"].apply(preprocess)

# Check all cleaned tickets
errors = tickets[
    tickets["cleaned"].str.contains(r"[^a-z\s]", regex=True)
]

print("Total tickets:", len(tickets))
print("Cleaning errors:", len(errors))
print("\nFirst 5 examples:")

print(tickets[["ticket_text", "cleaned"]].head().to_string(index=False))

assert len(errors) == 0, "Cleaning errors found!"

print("\nAll 900 tickets passed cleaning!")



# Bag of Words
bow_vectorizer = CountVectorizer()
bow_matrix = bow_vectorizer.fit_transform(tickets["processed"])

# TF-IDF
tfidf_vectorizer = TfidfVectorizer()
tfidf_matrix = tfidf_vectorizer.fit_transform(tickets["processed"])

# Calculate sparsity
bow_zero = 100 * (1 - bow_matrix.nnz / (bow_matrix.shape[0] * bow_matrix.shape[1]))
tfidf_zero = 100 * (1 - tfidf_matrix.nnz / (tfidf_matrix.shape[0] * tfidf_matrix.shape[1]))

print("\n--- Bag of Words ---")
print("Vocabulary size:", len(bow_vectorizer.vocabulary_))
print("Matrix shape:", bow_matrix.shape)
print("Zero cells:", round(bow_zero, 2), "%")

print("\n--- TF-IDF ---")
print("Vocabulary size:", len(tfidf_vectorizer.vocabulary_))
print("Matrix shape:", tfidf_matrix.shape)
print("Zero cells:", round(tfidf_zero, 2), "%")


import numpy as np
from src.text import tfidf_manual

corpus = tickets["processed"].tolist()

doc_index = 0
term = "refund"

manual_score = tfidf_manual(corpus, doc_index, term)

print("\n--- Manual TF-IDF ---")
print("Ticket:", doc_index)
print("Term:", term)
print("Manual TF-IDF score:", round(manual_score, 4))

# Top 5 TF-IDF terms in the first ticket
feature_names = tfidf_vectorizer.get_feature_names_out()
row = tfidf_matrix[doc_index].toarray().flatten()

top_indices = np.argsort(row)[-5:][::-1]

print("\nTop 5 terms:")
for i in top_indices:
    print(feature_names[i], round(row[i], 4))



print("\n--- Ticket Category Distribution ---")

print(tickets["category"].value_counts())

print("\nCategory percentages:")
print(
    tickets["category"].value_counts(normalize=True).mul(100).round(2)
)