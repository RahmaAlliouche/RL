import csv
import numpy as np
import pandas as pd
from tqdm import tqdm
from stable_baselines3 import DQN
import shap
import torch
from simulator.ids_env import IDSResponseEnv


# -----------------------------
# 1️⃣ Load environment & model
# -----------------------------
csv_path = "Dataset.csv"
env = IDSResponseEnv(csv_path)
model = DQN.load("ids_dqn_agent")

# -----------------------------
# 2️⃣ Initialize tracking variables
# -----------------------------
done = False
total_reward = 0
attacks_blocked = 0
false_positives = 0
missed_attacks = 0
step = 0

# -----------------------------
# 3️⃣ Prepare SHAP explainer
# -----------------------------
data = pd.read_csv(csv_path)
feature_columns = ["Srate","Drate","Rate","Protocol Type","flow_duration",
                   "syn_count","ack_count","Tot size","IAT","Weight"]
X = data[feature_columns].values

# Use 100 random samples as background dataset for SHAP
background = X[np.random.choice(X.shape[0], 100, replace=False)]

# Extract Q-network from DQN agent
q_net = model.policy.q_net

def predict_q_values(obs_array):
    """Return Q-values for all actions"""
    obs_tensor = torch.tensor(obs_array, dtype=torch.float32)
    with torch.no_grad():
        q_values = q_net(obs_tensor).numpy()
    return q_values

# KernelExplainer (slow for very large datasets, consider sampling)
explainer = shap.KernelExplainer(predict_q_values, background)

# -----------------------------
# 4️⃣ Prepare CSV log
# -----------------------------
log_file = "auto_response_shap_log.csv"
with open(log_file, mode="w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(
        ["Step", "Action", "Reward", "Attacks_Blocked", "False_Positives", "Missed_Attacks"] +
        [f"SHAP_{feat}" for feat in feature_columns]
    )

# -----------------------------
# 5️⃣ Auto-response + SHAP loop
# -----------------------------
obs = env.reset()

print("🚀 Starting Auto-Response Evaluation with SHAP...")

while not done:
    obs_array = obs.reshape(1, -1)

    # Predict action from trained DQN agent
    q_values = predict_q_values(obs_array)
    action = int(np.argmax(q_values))

    # Step in environment
    obs, reward, done, info = env.step(action)
    total_reward += reward

    # Update metrics
    if reward == 10:
        attacks_blocked += 1
    elif reward == -10:
        false_positives += 1
    elif reward == -20:
        missed_attacks += 1

    # Compute SHAP values for this observation
    shap_values = explainer.shap_values(obs_array)  # list of arrays per action
    shap_for_action = shap_values[action][0]        # pick the action taken

    # Log to CSV
    with open(log_file, mode="a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([step+1, action, reward, attacks_blocked, false_positives, missed_attacks] +
                        shap_for_action.tolist())

    step += 1

# -----------------------------
# 6️⃣ Print final summary
# -----------------------------
print("\n=== Auto-Response Evaluation Summary with SHAP ===")
print(f"Steps: {step}")
print(f"Total Reward: {total_reward}")
print(f"Attacks Blocked: {attacks_blocked}")
print(f"False Positives: {false_positives}")
print(f"Missed Attacks: {missed_attacks}")
print(f"Log file saved at: {log_file}")
print("================================================\n")
