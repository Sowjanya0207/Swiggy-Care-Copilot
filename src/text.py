import re
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from sentence_transformers import SentenceTransformer



stemmer = PorterStemmer()


def clean_text(s):
    """Clean and tokenize ticket text."""

    s = str(s).lower()

    # Remove URLs
    s = re.sub(r'http\S+|www\.\S+', '', s)

    # Remove order references
    s = re.sub(r'order\s*#?\s*ord\d+', '', s)
    s = re.sub(r'\bord\d+\b', '', s)

    # Remove user mentions
    s = re.sub(r'@\w+', '', s)

    # Remove hashtags
    s = re.sub(r'#\w+', '', s)

    # Remove punctuation and digits
    s = re.sub(r'[^a-z\s]', ' ', s)

    # Tokenize into words
    words = s.split()

    return " ".join(words)


def preprocess(s):
    """Remove stopwords and apply Porter stemming."""

    cleaned = clean_text(s)

    words = cleaned.split()

    words = [
        stemmer.stem(word)
        for word in words
        if word not in ENGLISH_STOP_WORDS
    ]

    return " ".join(words)



def tfidf_manual(corpus, doc_index, term):

    document = corpus[doc_index].split()

    # Term Frequency
    tf = document.count(term) / len(document) if document else 0

    # Inverse Document Frequency
    total_docs = len(corpus)

    docs_with_term = sum(
        1 for doc in corpus if term in doc.split()
    )

    idf = math.log(total_docs / docs_with_term) if docs_with_term else 0

    return tf * idf 




# Neural network architecture
class TicketMLP(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(384, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 6)
        )

    def forward(self, x):
        return self.network(x)


# Load models once
embedding_model = None
ticket_model = None
ticket_classes = None


def classify_ticket(text):

    global embedding_model, ticket_model, ticket_classes

    if embedding_model is None:

        embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

        checkpoint = torch.load(
            "models/ticket_mlp_v1.pt",
            map_location="cpu",
            weights_only=True
        )

        ticket_model = TicketMLP()
        ticket_model.load_state_dict(checkpoint["model_state_dict"])
        ticket_model.eval()

        ticket_classes = checkpoint["classes"]

    cleaned = clean_text(text)

    embedding = embedding_model.encode([cleaned])

    tensor = torch.tensor(embedding, dtype=torch.float32)

    with torch.no_grad():
        output = ticket_model(tensor)
        probabilities = F.softmax(output, dim=1)

    predicted_index = torch.argmax(probabilities, dim=1).item()

    category = ticket_classes[predicted_index]
    confidence = probabilities[0, predicted_index].item()

    return category, confidence