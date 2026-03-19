import numpy as np
from pettingzoo.utils.wrappers.base_parallel import BaseParallelWrapper
from envs.metrics_buffer import SHARED_METRICS


class RecordMetricsWrapper(BaseParallelWrapper):
    def step(self, actions):
        obs, rewards, terms, truncs, infos = self.env.step(actions)
        world = self.env.unwrapped.world

        # Physics with +0.02 tolerance buffer
        occ = sum(1 for l in world.landmarks if
                  any(np.linalg.norm(a.state.p_pos - l.state.p_pos) <= (a.size + l.size + 0.02) for a in world.agents))
        cols = sum(1 for i, a in enumerate(world.agents) for j, b in enumerate(world.agents) if
                   i > j and np.linalg.norm(a.state.p_pos - b.state.p_pos) <= (a.size + b.size + 0.02))

        # WRITE DIRECTLY TO EXTERNAL RAM STICK
        SHARED_METRICS["collisions"].append(cols)
        SHARED_METRICS["obs_rates"].append(occ / len(world.landmarks))

        return obs, rewards, terms, truncs, infos


# Keep your make_env function exactly the same below this.
def make_env(n_agents=3, max_cycles=25, n_envs=8, wrapper_class=None):
    from pettingzoo.mpe import simple_spread_v3
    import supersuit as ss
    from stable_baselines3.common.vec_env import VecMonitor

    env = simple_spread_v3.parallel_env(N=n_agents, max_cycles=max_cycles, continuous_actions=False)
    env = RecordMetricsWrapper(env)

    if wrapper_class:
        env = wrapper_class(env)

    env = ss.pettingzoo_env_to_vec_env_v1(env)
    env = ss.concat_vec_envs_v1(env, num_vec_envs=n_envs, num_cpus=0, base_class="stable_baselines3")
    env = VecMonitor(env)
    return env