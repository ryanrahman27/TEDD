"""
Deep Reinforcement Learning agent for drone navigation.

This module implements various RL algorithms optimized for drone
navigation and obstacle avoidance tasks.
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from typing import Tuple, Dict, Any, Optional
import gym
from loguru import logger

from stable_baselines3 import PPO, SAC, TD3
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize
from stable_baselines3.common.callbacks import EvalCallback, StopTrainingOnRewardThreshold


class DroneAgent:
    """
    Deep RL agent for autonomous drone navigation.
    
    Supports multiple RL algorithms and provides a unified interface
    for training and deployment.
    """
    
    def __init__(self, 
                 algorithm: str = 'PPO',
                 env: gym.Env = None,
                 model_path: Optional[str] = None):
        """
        Initialize the drone agent.
        
        Args:
            algorithm: RL algorithm to use ('PPO', 'SAC', 'TD3')
            env: Training environment
            model_path: Path to pre-trained model
        """
        self.algorithm = algorithm.upper()
        self.env = env
        self.model = None
        self.training_stats = {}
        
        # Algorithm-specific parameters
        self._setup_algorithm_params()
        
        # Initialize model
        if model_path:
            self.load_model(model_path)
        else:
            self._create_model()
        
        logger.info(f"Drone agent initialized with {self.algorithm} algorithm")
    
    def _setup_algorithm_params(self):
        """Setup algorithm-specific parameters."""
        if self.algorithm == 'PPO':
            self.algorithm_params = {
                'learning_rate': 3e-4,
                'n_steps': 2048,
                'batch_size': 64,
                'n_epochs': 10,
                'gamma': 0.99,
                'gae_lambda': 0.95,
                'clip_range': 0.2,
                'ent_coef': 0.01,
                'vf_coef': 0.5,
                'max_grad_norm': 0.5
            }
        elif self.algorithm == 'SAC':
            self.algorithm_params = {
                'learning_rate': 3e-4,
                'buffer_size': 100000,
                'learning_starts': 1000,
                'batch_size': 256,
                'tau': 0.005,
                'gamma': 0.99,
                'train_freq': 1,
                'gradient_steps': 1,
                'ent_coef': 'auto',
                'target_update_interval': 1,
                'target_entropy': 'auto'
            }
        elif self.algorithm == 'TD3':
            self.algorithm_params = {
                'learning_rate': 3e-4,
                'buffer_size': 100000,
                'learning_starts': 1000,
                'batch_size': 256,
                'tau': 0.005,
                'gamma': 0.99,
                'train_freq': 1,
                'gradient_steps': 1,
                'policy_delay': 2,
                'target_policy_noise': 0.2,
                'target_noise_clip': 0.5
            }
        else:
            raise ValueError(f"Unsupported algorithm: {self.algorithm}")
    
    def _create_model(self):
        """Create the RL model."""
        if not self.env:
            raise ValueError("Environment must be provided to create model")
        
        # Create vectorized environment
        vec_env = make_vec_env(lambda: self.env, n_envs=4)
        vec_env = VecNormalize(vec_env, norm_obs=True, norm_reward=True)
        
        if self.algorithm == 'PPO':
            self.model = PPO(
                'MlpPolicy',
                vec_env,
                verbose=1,
                **self.algorithm_params
            )
        elif self.algorithm == 'SAC':
            self.model = SAC(
                'MlpPolicy',
                vec_env,
                verbose=1,
                **self.algorithm_params
            )
        elif self.algorithm == 'TD3':
            self.model = TD3(
                'MlpPolicy',
                vec_env,
                verbose=1,
                **self.algorithm_params
            )
        
        logger.info(f"Created {self.algorithm} model")
    
    def train(self, 
              total_timesteps: int = 100000,
              eval_freq: int = 10000,
              save_freq: int = 50000,
              model_save_path: str = "models/drone_agent") -> Dict[str, Any]:
        """
        Train the RL agent.
        
        Args:
            total_timesteps: Total training timesteps
            eval_freq: Evaluation frequency
            save_freq: Model save frequency
            model_save_path: Path to save trained model
            
        Returns:
            Training statistics
        """
        if not self.model:
            raise ValueError("Model not initialized")
        
        logger.info(f"Starting training for {total_timesteps} timesteps")
        
        # Setup callbacks
        callbacks = []
        
        # Evaluation callback
        eval_callback = EvalCallback(
            self.model.get_env(),
            best_model_save_path=f"{model_save_path}_best",
            log_path=f"{model_save_path}_logs",
            eval_freq=eval_freq,
            deterministic=True,
            render=False
        )
        callbacks.append(eval_callback)
        
        # Stop training on reward threshold
        stop_callback = StopTrainingOnRewardThreshold(reward_threshold=1000, verbose=1)
        callbacks.append(stop_callback)
        
        # Train the model
        self.model.learn(
            total_timesteps=total_timesteps,
            callback=callbacks,
            progress_bar=True
        )
        
        # Save final model
        self.model.save(model_save_path)
        logger.info(f"Training completed. Model saved to {model_save_path}")
        
        # Collect training statistics
        self.training_stats = {
            'total_timesteps': total_timesteps,
            'algorithm': self.algorithm,
            'final_reward': self._evaluate_performance()
        }
        
        return self.training_stats
    
    def predict(self, observation: np.ndarray, deterministic: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict action for given observation.
        
        Args:
            observation: Current state observation
            deterministic: Whether to use deterministic policy
            
        Returns:
            Action and value (if available)
        """
        if not self.model:
            raise ValueError("Model not loaded")
        
        action, _ = self.model.predict(observation, deterministic=deterministic)
        return action, None
    
    def evaluate(self, n_episodes: int = 10) -> Dict[str, float]:
        """
        Evaluate the trained agent.
        
        Args:
            n_episodes: Number of evaluation episodes
            
        Returns:
            Evaluation metrics
        """
        if not self.model:
            raise ValueError("Model not loaded")
        
        episode_rewards = []
        episode_lengths = []
        success_rate = 0
        
        for episode in range(n_episodes):
            obs = self.env.reset()
            episode_reward = 0
            episode_length = 0
            done = False
            
            while not done:
                action, _ = self.predict(obs, deterministic=True)
                obs, reward, done, info = self.env.step(action)
                episode_reward += reward
                episode_length += 1
            
            episode_rewards.append(episode_reward)
            episode_lengths.append(episode_length)
            
            # Check if episode was successful
            if info.get('distance_to_target', float('inf')) < 2.0:
                success_rate += 1
        
        success_rate /= n_episodes
        
        return {
            'mean_reward': np.mean(episode_rewards),
            'std_reward': np.std(episode_rewards),
            'mean_length': np.mean(episode_lengths),
            'std_length': np.std(episode_lengths),
            'success_rate': success_rate
        }
    
    def _evaluate_performance(self) -> float:
        """Evaluate current model performance."""
        eval_results = self.evaluate(n_episodes=5)
        return eval_results['mean_reward']
    
    def save_model(self, path: str):
        """Save the trained model."""
        if not self.model:
            raise ValueError("No model to save")
        
        self.model.save(path)
        logger.info(f"Model saved to {path}")
    
    def load_model(self, path: str):
        """Load a pre-trained model."""
        if self.algorithm == 'PPO':
            self.model = PPO.load(path)
        elif self.algorithm == 'SAC':
            self.model = SAC.load(path)
        elif self.algorithm == 'TD3':
            self.model = TD3.load(path)
        else:
            raise ValueError(f"Unsupported algorithm: {self.algorithm}")
        
        logger.info(f"Model loaded from {path}")
    
    def get_action_explanation(self, observation: np.ndarray) -> Dict[str, Any]:
        """
        Get explanation for the agent's action.
        
        Args:
            observation: Current state observation
            
        Returns:
            Action explanation and confidence
        """
        action, _ = self.predict(observation, deterministic=False)
        
        # Analyze action components
        thrust = action[:3]
        angular_velocity = action[3:]
        
        # Calculate action magnitude and direction
        thrust_magnitude = np.linalg.norm(thrust)
        angular_magnitude = np.linalg.norm(angular_velocity)
        
        # Determine primary action type
        if thrust_magnitude > angular_magnitude:
            action_type = "translational"
            primary_direction = self._get_direction_name(thrust)
        else:
            action_type = "rotational"
            primary_direction = self._get_rotation_name(angular_velocity)
        
        return {
            'action': action.tolist(),
            'action_type': action_type,
            'primary_direction': primary_direction,
            'thrust_magnitude': float(thrust_magnitude),
            'angular_magnitude': float(angular_magnitude),
            'confidence': self._calculate_action_confidence(observation, action)
        }
    
    def _get_direction_name(self, thrust: np.ndarray) -> str:
        """Get human-readable direction name for thrust vector."""
        directions = ['forward', 'backward', 'left', 'right', 'up', 'down']
        max_idx = np.argmax(np.abs(thrust))
        
        if max_idx < 3:  # x, y, z components
            if thrust[max_idx] > 0:
                return directions[max_idx * 2]
            else:
                return directions[max_idx * 2 + 1]
        
        return "unknown"
    
    def _get_rotation_name(self, angular_velocity: np.ndarray) -> str:
        """Get human-readable rotation name for angular velocity."""
        rotations = ['roll_left', 'roll_right', 'pitch_up', 'pitch_down', 'yaw_left', 'yaw_right']
        max_idx = np.argmax(np.abs(angular_velocity))
        
        if max_idx < 3:  # roll, pitch, yaw components
            if angular_velocity[max_idx] > 0:
                return rotations[max_idx * 2]
            else:
                return rotations[max_idx * 2 + 1]
        
        return "unknown"
    
    def _calculate_action_confidence(self, observation: np.ndarray, action: np.ndarray) -> float:
        """Calculate confidence in the predicted action."""
        # Simplified confidence calculation
        # In practice, this would use uncertainty estimation techniques
        
        # Check if action is within reasonable bounds
        action_magnitude = np.linalg.norm(action)
        max_reasonable_magnitude = 2.0  # Based on action space
        
        if action_magnitude > max_reasonable_magnitude:
            return 0.5  # Lower confidence for extreme actions
        else:
            return 0.8  # Higher confidence for reasonable actions
    
    def get_training_stats(self) -> Dict[str, Any]:
        """Get training statistics."""
        return self.training_stats.copy()
    
    def set_environment(self, env: gym.Env):
        """Set the training environment."""
        self.env = env
        logger.info("Environment set for agent")
