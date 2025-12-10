from stable_baselines3 import DQN
from simulator.ids_env import IDSResponseEnv

env = IDSResponseEnv("Dataset.csv")
model = DQN.load("ids_dqn_agent")

obs = env.reset()
done = False
total_reward = 0

while not done:
    action, _ = model.predict(obs)
    obs, reward, done, info = env.step(action)
    total_reward += reward

print("Total reward using trained agent:", total_reward)
