import gymnasium as gym
from environment.env import CrowdSim

def make_env(seed, render_mode):
    # This creates a unique function for each environment instance
    def _init():
        # Initialize the environment
        env = CrowdSim(seed=seed, render_mode=render_mode)
        return env
    return _init

class MultiEnvManager:
    def __init__(self, seed=0, num_envs=10, render_mode=None):
        """
        Args:
            env_class: The uninstantiated class (MyCustomEnv)
            num_envs: Number of parallel instances
            render_mode: Only passed to the first env to avoid multiple windows
        """
        self.num_envs = num_envs
        
        # Define a list of functions that return environment instances
        # We only enable rendering for the first environment to save resources
        self.env_fns = [make_env(i + seed, render_mode) for i in range(num_envs)]
    
        # AsyncVectorEnv runs each env in a separate CPU process, default
        # SyncVectorEnv, option
        self.venv = gym.vector.AsyncVectorEnv(self.env_fns)

        # Expose the spaces to the Manager level
        # This allows you to call manager.observation_space directly
        self.observation_space = self.venv.single_observation_space
        self.action_space = self.venv.single_action_space

    @property
    def single_observation_space(self):
        return self.venv.single_observation_space

    @property
    def single_action_space(self):
        return self.venv.single_action_space
    
    def reset_at_indices(self, indices, seed=None):
        """
        Resets specific environments by their ID.
        Example: manager.reset_at_indices([0, 2, 4])
        """
        if isinstance(indices, int):
            indices = [indices]
            
        partial_obs, partial_info = self.venv.reset(seed=seed, indices=indices)
        return partial_obs, partial_info

    def reset(self, seed=None):
        # Gymnasium handles distributing seeds to all sub-environments automatically
        return self.venv.reset(seed=seed)

    def step(self, actions):
        """
        actions: numpy array of shape (num_envs, 2)
        """
        obs, rewards, terminateds, truncateds, infos = self.venv.step(actions)
        return obs, rewards, terminateds, truncateds, infos

    def close(self):
        self.venv.close()