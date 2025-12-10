# evaluation_report.py
import pandas as pd
import numpy as np
from sklearn.metrics import precision_recall_fscore_support, accuracy_score, confusion_matrix

CSV = "auto_response_log.csv"  # file produced by your auto-response run

df = pd.read_csv(CSV)

# Ensure is_attack exists: if not try to infer from reward
if "is_attack" not in df.columns:
    # try derive: reward 10 or -20 indicate attack present in that step historically in your setup
    df["is_attack"] = df["Reward"].apply(lambda r: 1 if r in [10, -20] else 0)

# Map actions to names if not present
action_names = {0: "block_ip", 1: "rate_limit", 2: "alert_admin", 3: "do_nothing"}
if "action_name" not in df.columns:
    df["action_name"] = df["Action"].map(action_names)

# Basic counts
n_steps = len(df)
n_attacks = int(df["is_attack"].sum())
n_benign = n_steps - n_attacks
print(f"Total steps: {n_steps:,}, Attacks: {n_attacks:,}, Benign: {n_benign:,}")

# For detection-oriented metrics we compare (is_attack) vs (agent treats as mitigation)
# Define agent_predict_attack: treat block or rate_limit as predicting 'attack'
df["agent_predict_attack"] = df["Action"].apply(lambda a: 1 if a in [0, 1] else 0)

precision, recall, f1, _ = precision_recall_fscore_support(df["is_attack"], df["agent_predict_attack"], average="binary", zero_division=0)
acc = accuracy_score(df["is_attack"], df["agent_predict_attack"])
print("\n=== Detection-style metrics (agent action => attack?) ===")
print(f"Accuracy: {acc:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1-score: {f1:.4f}")

# Action vs true label confusion matrix
print("\n=== Action counts by true label (rows=true label 1=attack,0=benign) ===")
table = pd.crosstab(df["is_attack"], df["Action"], rownames=["is_attack"], colnames=["Action"])
table.columns = [action_names.get(c, str(c)) for c in table.columns]
print(table)

# Per-action precision/recall against is_attack (how often each action occurs on true attack)
print("\n=== Per-action stats (freq on attack / freq on benign) ===")
per_action = []
for a in sorted(df["Action"].unique()):
    name = action_names.get(a, str(a))
    df_a = df[df["Action"] == a]
    on_attack = df_a["is_attack"].sum()
    on_benign = len(df_a) - on_attack
    per_action.append((a, name, len(df_a), int(on_attack), int(on_benign), int(on_attack)/max(1,len(df_a))))
per_action_df = pd.DataFrame(per_action, columns=["Action","Name","Count","OnAttack","OnBenign","FracOnAttack"])
print(per_action_df.to_string(index=False))

# Save summary
summary = {
    "total_steps": n_steps,
    "attacks": n_attacks,
    "benign": n_benign,
    "accuracy": acc,
    "precision": precision,
    "recall": recall,
    "f1": f1
}
pd.Series(summary).to_csv("evaluation_summary.csv")
print("\nSaved summary to evaluation_summary.csv")
