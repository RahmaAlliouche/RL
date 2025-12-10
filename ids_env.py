import gym
from gym import spaces
import numpy as np
from simulator.traffic_simulator import TrafficSimulator

class IDSResponseEnv(gym.Env):
    """
    Gym environment for RL-based IDS auto-response.
    """

    metadata = {'render.modes': ['human']}

    def __init__(self, csv_path):
        super(IDSResponseEnv, self).__init__()

        # Initialize the underlying traffic simulator
        self.simulator = TrafficSimulator(csv_path)

        # Observation: 10 features
        self.obs_size = len(self.simulator.feature_cols)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.obs_size,), dtype=np.float32
        )

        # Action: 4 discrete actions
        self.action_space = spaces.Discrete(4)

    def reset(self):
        """
        Reset environment to start a new episode
        """
        obs = self.simulator.reset()
        return obs

    def step(self, action):
        """
        Apply an action, get next state and reward
        """
        reward, done = self.simulator.apply_action_and_advance(action)
        obs = self.simulator.get_observation()
        info = {}  # can add extra info if needed
        return obs, reward, done, info

    def render(self, mode='human'):
        """
        Optional: print basic info
        """
        print(f"Step: {self.simulator.current_step}")
