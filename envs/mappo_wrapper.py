import numpy as np
import gymnasium as gym
from pettingzoo.utils.wrappers.base_parallel import BaseParallelWrapper

class GlobalStateWrapper(BaseParallelWrapper):
    def __init__(self, env):
        super().__init__(env)
        sample = self.env.observation_space(self.possible_agents[0]).shape[0]
        self.total_dim = sample * len(self.possible_agents)
        self.observation_spaces = {
            a: gym.spaces.Box(low=-np.inf, high=np.inf, shape=(self.total_dim,), dtype=np.float32)
            for a in self.possible_agents
        }

    def observation_space(self, agent):
        return self.observation_spaces[agent]

    def step(self, actions):
        obs, rewards, terms, truncs, infos = self.env.step(actions)
        g_obs = np.concatenate([obs[a] for a in self.possible_agents]).astype(np.float32)
        return {a: g_obs for a in self.possible_agents}, rewards, terms, truncs, infos

    def reset(self, seed=None, options=None):
        obs, infos = self.env.reset(seed=seed, options=options)
        g_obs = np.concatenate([obs[a] for a in self.possible_agents]).astype(np.float32)
        return {a: g_obs for a in self.possible_agents}, infos