import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer

from src.text import clean_text

# Load tickets
tickets = pd.read_csv("data/raw/tickets.csv")

# Lightly clean ticket text (no stemming)
texts = tickets["ticket_text"].apply(clean_text).tolist()

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Generate embeddings
embeddings = model.encode(texts)

# Verify dimensions
print("Embedding shape:", embeddings.shape)
print("Number of tickets:", len(embeddings))
print("Embedding dimensions:", embeddings.shape[1])

assert embeddings.shape == (900, 384)

# Save embeddings
np.save("data/processed/ticket_embeddings.npy", embeddings)

print("Embeddings saved successfully!") 