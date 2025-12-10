from stable_baselines3 import DQN
from simulator.ids_env import IDSResponseEnv

# Load environment + trained model
csv_path = "Dataset.csv"
env = IDSResponseEnv(csv_path)
model = DQN.load("ids_dqn_agent")

obs = env.reset()
done = False
total_reward = 0
step = 0

attack_blocked = 0
false_positive = 0
missed_attack = 0

while not done:
    action, _ = model.predict(obs)
    obs, reward, done, info = env.step(action)
    
    total_reward += reward
    step += 1

    # Analyse action effects
    if reward == 10:
        attack_blocked += 1
    elif reward == -10:
        false_positive += 1
    elif reward == -20:
        missed_attack += 1

print("\n=== Evaluation Summary ===")
print("Steps:", step)
print("Total Reward:", total_reward)
print("Attacks Blocked:", attack_blocked)
print("False Positives:", false_positive)
print("Missed Attacks:", missed_attack)
print("==========================\n")
