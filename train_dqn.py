import gym
from stable_baselines3 import DQN
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback
from simulator.ids_env import IDSResponseEnv

# -----------------------------
# Optional: callback to monitor training
# -----------------------------
class RewardLoggerCallback(BaseCallback):
    """
    Logs average reward every N steps
    """
    def __init__(self, verbose=1):
        super(RewardLoggerCallback, self).__init__(verbose)
        self.episode_rewards = []
        self.episode_reward = 0

    def _on_step(self) -> bool:
        reward = self.locals.get("rewards")
        if reward is not None:
            self.episode_reward += reward
        done = self.locals.get("dones")
        if done:
            self.episode_rewards.append(self.episode_reward)
            if len(self.episode_rewards) % 10 == 0:
                avg_reward = sum(self.episode_rewards[-10:]) / 10
                print(f"Episode {len(self.episode_rewards)}, Average Reward: {avg_reward}")
            self.episode_reward = 0
        return True

# -----------------------------
# 1️⃣ Create environment
# -----------------------------
csv_path = "Dataset.csv"
env = DummyVecEnv([lambda: IDSResponseEnv(csv_path)])

# -----------------------------
# 2️⃣ Create DQN agent
# -----------------------------
model = DQN(
    "MlpPolicy", 
    env, 
    verbose=1, 
    learning_rate=1e-3, 
    buffer_size=50000,
    learning_starts=1000,
    batch_size=64,
    gamma=0.99,
    exploration_fraction=0.2,
    exploration_final_eps=0.05,
    target_update_interval=1000
)

# -----------------------------
# 3️⃣ Train the agent
# -----------------------------
total_timesteps = 200_000  # you can increase this for better performance
callback = RewardLoggerCallback()

model.learn(total_timesteps=total_timesteps, callback=callback)

# -----------------------------
# 4️⃣ Save the trained model
# -----------------------------
model.save("ids_dqn_agent")
print("✅ Training complete. Model saved as ids_dqn_agent.zip")
