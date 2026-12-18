import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, f1_score

# Load embeddings and labels
X = np.load("data/processed/ticket_embeddings.npy")

tickets = pd.read_csv("data/raw/tickets.csv")
encoder = LabelEncoder()
y = encoder.fit_transform(tickets["category"])

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Convert to PyTorch tensors
X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.long)
y_test = torch.tensor(y_test, dtype=torch.long)

# Define neural network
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


model = TicketMLP()

# Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001,
    weight_decay=0.0001
)

# Training
loss_history = []

for epoch in range(100):

    model.train()

    optimizer.zero_grad()

    outputs = model(X_train)

    loss = criterion(outputs, y_train)

    loss.backward()

    optimizer.step()

    if (epoch + 1) % 10 == 0:
        loss_history.append((epoch + 1, loss.item()))
        print(f"Epoch {epoch + 1}, Loss: {loss.item():.4f}")

# Evaluation
model.eval()

with torch.no_grad():
    outputs = model(X_test)
    predictions = torch.argmax(outputs, dim=1)

y_pred = predictions.numpy()
y_true = y_test.numpy()

print("\nAccuracy:", (y_pred == y_true).mean())

print("\nMacro F1:")
print(f1_score(y_true, y_pred, average="macro"))

print("\nClassification Report:")
print(classification_report(
    y_true,
    y_pred,
    target_names=encoder.classes_
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_true, y_pred))

# Save model
torch.save({
    "model_state_dict": model.state_dict(),
    "classes": encoder.classes_.tolist()
}, "models/ticket_mlp_v1.pt")

print("\nPyTorch model saved successfully!")


# Error analysis
test_indices = train_test_split(
    np.arange(len(y)),
    test_size=0.2,
    random_state=42,
    stratify=y
)[1]

results = pd.DataFrame({
    "ticket_text": tickets.iloc[test_indices]["ticket_text"].values,
    "actual": encoder.inverse_transform(y_true),
    "predicted": encoder.inverse_transform(y_pred)
})

errors = results[results["actual"] != results["predicted"]]

print("\n--- Misclassified Tickets ---")
print(errors[["ticket_text", "actual", "predicted"]].to_string(index=False))

errors.to_csv(
    "data/processed/ticket_errors.csv",
    index=False
)

print("\nError analysis saved!")