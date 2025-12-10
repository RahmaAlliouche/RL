import csv
from tqdm import tqdm
from stable_baselines3 import DQN
from simulator.ids_env import IDSResponseEnv

# -----------------------------
# 1️⃣ Load environment & model
# -----------------------------
csv_path = "Dataset.csv"        # your CSV file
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

# Prepare CSV log file
log_file = "auto_response_log.csv"
with open(log_file, mode="w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Step", "Action", "Reward", "Attacks_Blocked", "False_Positives", "Missed_Attacks"])

obs = env.reset()

# -----------------------------
# 3️⃣ Auto-response loop
# -----------------------------
print("🚀 Starting Auto-Response Evaluation...")
# Use length of dataset in the simulator
n_steps = len(env.simulator.data)  # env.simulator.data contains all flows
for step in tqdm(range(n_steps), desc="Processing flows"):
    # Predict action using trained agent
    action, _ = model.predict(obs, deterministic=True)
    
    # Apply action in the environment
    obs, reward, done, info = env.step(action)
    total_reward += reward

    # Update metrics
    if reward == 10:
        attacks_blocked += 1
    elif reward == -10:
        false_positives += 1
    elif reward == -20:
        missed_attacks += 1

    # Log per-step action
    with open(log_file, mode="a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([step+1, action, reward, attacks_blocked, false_positives, missed_attacks])

    if done:
        break

# -----------------------------
# 4️⃣ Print final summary
# -----------------------------
print("\n=== Auto-Response Evaluation Summary ===")
print(f"Steps: {step+1}")
print(f"Total Reward: {total_reward}")
print(f"Attacks Blocked: {attacks_blocked}")
print(f"False Positives: {false_positives}")
print(f"Missed Attacks: {missed_attacks}")
print(f"Log file saved at: {log_file}")
print("=======================================\n")
