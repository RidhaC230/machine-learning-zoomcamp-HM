
import json
import numpy as np
from pathlib import Path

folder = Path("runs/reference")

with open(folder / "history_baseline.json") as f:
    baseline = json.load(f)

with open(folder / "history_augmented.json") as f:
    augmented = json.load(f)

# Q1
q1 = "nn.BCEWithLogitsLoss()"

# Q2
q2 = 20073473

# Q3
q3 = round(float(np.median(baseline["train_accuracy"])), 2)

# Q4
q4 = round(float(np.std(baseline["train_loss"])), 3)

# Q5
q5 = round(float(np.mean(augmented["evaluation_loss"])), 3)

# Q6
q6 = round(float(np.mean(augmented["evaluation_accuracy"][-5:])), 2)

print("Homework 08 Answers")
print("===================")

for i, answer in enumerate([q1, q2, q3, q4, q5, q6], 1):
    print(f"Q{i}: {answer}")
