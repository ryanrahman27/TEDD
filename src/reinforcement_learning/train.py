"""
Training script for TEDD reinforcement learning system.

This script provides comprehensive training capabilities for the drone
navigation RL agent with various algorithms and configurations.
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, Any, List
import os
import json
from datetime import datetime
from loguru import logger

from drone_env import DroneNavigationEnv
from drone_agent import DroneAgent


class RLTrainingManager:
    """
    Comprehensive training manager for drone RL agents.
    
    Handles training configuration, monitoring, and evaluation
    across different RL algorithms and hyperparameters.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the training manager.
        
        Args:
            config: Training configuration dictionary
        """
        self.config = config
        self.training_results = {}
        self.best_models = {}
        
        # Create output directories
        self._create_directories()
        
        logger.info("RL Training Manager initialized")
    
    def _create_directories(self):
        """Create necessary directories for training outputs."""
        directories = [
            'models',
            'logs',
            'plots',
            'results',
            'checkpoints'
        ]
        
        for directory in directories:
            os.makedirs(directory, exist_ok=True)
    
    def train_agent(self, 
                   algorithm: str,
                   env_config: Dict[str, Any],
                   training_config: Dict[str, Any]) -> Dict[str, Any]:
        """
        Train a single RL agent.
        
        Args:
            algorithm: RL algorithm to use
            env_config: Environment configuration
            training_config: Training configuration
            
        Returns:
            Training results
        """
        logger.info(f"Starting training for {algorithm} algorithm")
        
        # Create environment
        env = DroneNavigationEnv(**env_config)
        
        # Create agent
        agent = DroneAgent(algorithm=algorithm, env=env)
        
        # Setup training parameters
        model_save_path = f"models/drone_{algorithm}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        # Train the agent
        training_stats = agent.train(
            total_timesteps=training_config['total_timesteps'],
            eval_freq=training_config['eval_freq'],
            save_freq=training_config['save_freq'],
            model_save_path=model_save_path
        )
        
        # Evaluate the trained agent
        eval_results = agent.evaluate(n_episodes=training_config['eval_episodes'])
        
        # Store results
        results = {
            'algorithm': algorithm,
            'training_stats': training_stats,
            'evaluation': eval_results,
            'model_path': model_save_path,
            'timestamp': datetime.now().isoformat()
        }
        
        self.training_results[algorithm] = results
        
        # Save results
        self._save_training_results(results)
        
        logger.info(f"Training completed for {algorithm}")
        logger.info(f"Final performance: {eval_results['mean_reward']:.2f} ± {eval_results['std_reward']:.2f}")
        
        return results
    
    def compare_algorithms(self, 
                          algorithms: List[str],
                          env_config: Dict[str, Any],
                          training_config: Dict[str, Any]) -> Dict[str, Any]:
        """
        Compare multiple RL algorithms.
        
        Args:
            algorithms: List of algorithms to compare
            env_config: Environment configuration
            training_config: Training configuration
            
        Returns:
            Comparison results
        """
        logger.info(f"Comparing algorithms: {algorithms}")
        
        comparison_results = {}
        
        for algorithm in algorithms:
            logger.info(f"Training {algorithm}...")
            
            try:
                results = self.train_agent(algorithm, env_config, training_config)
                comparison_results[algorithm] = results
                
            except Exception as e:
                logger.error(f"Training failed for {algorithm}: {e}")
                comparison_results[algorithm] = {'error': str(e)}
        
        # Generate comparison report
        self._generate_comparison_report(comparison_results)
        
        return comparison_results
    
    def hyperparameter_sweep(self,
                            algorithm: str,
                            env_config: Dict[str, Any],
                            param_grid: Dict[str, List[Any]]) -> Dict[str, Any]:
        """
        Perform hyperparameter sweep for an algorithm.
        
        Args:
            algorithm: RL algorithm to optimize
            env_config: Environment configuration
            param_grid: Parameter grid for sweep
            
        Returns:
            Sweep results
        """
        logger.info(f"Starting hyperparameter sweep for {algorithm}")
        
        sweep_results = []
        
        # Generate parameter combinations
        param_combinations = self._generate_param_combinations(param_grid)
        
        for i, params in enumerate(param_combinations):
            logger.info(f"Testing combination {i+1}/{len(param_combinations)}: {params}")
            
            try:
                # Create environment with current parameters
                current_env_config = env_config.copy()
                if 'env_params' in params:
                    current_env_config.update(params['env_params'])
                
                env = DroneNavigationEnv(**current_env_config)
                
                # Create agent with current parameters
                agent = DroneAgent(algorithm=algorithm, env=env)
                
                # Update agent parameters
                for key, value in params.items():
                    if key != 'env_params' and hasattr(agent.model, key):
                        setattr(agent.model, key, value)
                
                # Train with current parameters
                training_stats = agent.train(
                    total_timesteps=params.get('total_timesteps', 50000),
                    model_save_path=f"models/sweep_{algorithm}_{i}"
                )
                
                # Evaluate performance
                eval_results = agent.evaluate(n_episodes=5)
                
                # Store results
                result = {
                    'params': params,
                    'training_stats': training_stats,
                    'evaluation': eval_results,
                    'timestamp': datetime.now().isoformat()
                }
                
                sweep_results.append(result)
                
            except Exception as e:
                logger.error(f"Hyperparameter combination failed: {e}")
                sweep_results.append({
                    'params': params,
                    'error': str(e),
                    'timestamp': datetime.now().isoformat()
                })
        
        # Find best parameters
        best_result = self._find_best_parameters(sweep_results)
        
        # Save sweep results
        self._save_sweep_results(algorithm, sweep_results, best_result)
        
        logger.info(f"Hyperparameter sweep completed for {algorithm}")
        logger.info(f"Best parameters: {best_result['params']}")
        
        return {
            'algorithm': algorithm,
            'sweep_results': sweep_results,
            'best_result': best_result
        }
    
    def _generate_param_combinations(self, param_grid: Dict[str, List[Any]]) -> List[Dict[str, Any]]:
        """Generate all parameter combinations from grid."""
        import itertools
        
        keys = list(param_grid.keys())
        values = list(param_grid.values())
        
        combinations = []
        for combination in itertools.product(*values):
            param_dict = dict(zip(keys, combination))
            combinations.append(param_dict)
        
        return combinations
    
    def _find_best_parameters(self, sweep_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Find the best parameter combination from sweep results."""
        valid_results = [r for r in sweep_results if 'error' not in r]
        
        if not valid_results:
            return {'error': 'No valid results found'}
        
        # Sort by mean reward
        best_result = max(valid_results, 
                         key=lambda x: x['evaluation']['mean_reward'])
        
        return best_result
    
    def _save_training_results(self, results: Dict[str, Any]):
        """Save training results to file."""
        filename = f"results/training_{results['algorithm']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        with open(filename, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        logger.info(f"Training results saved to {filename}")
    
    def _save_sweep_results(self, algorithm: str, sweep_results: List[Dict[str, Any]], best_result: Dict[str, Any]):
        """Save hyperparameter sweep results."""
        results = {
            'algorithm': algorithm,
            'sweep_results': sweep_results,
            'best_result': best_result,
            'timestamp': datetime.now().isoformat()
        }
        
        filename = f"results/sweep_{algorithm}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        with open(filename, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        logger.info(f"Sweep results saved to {filename}")
    
    def _generate_comparison_report(self, comparison_results: Dict[str, Any]):
        """Generate comparison report between algorithms."""
        report = {
            'timestamp': datetime.now().isoformat(),
            'algorithms': list(comparison_results.keys()),
            'comparison': {}
        }
        
        for algorithm, results in comparison_results.items():
            if 'error' not in results:
                report['comparison'][algorithm] = {
                    'mean_reward': results['evaluation']['mean_reward'],
                    'std_reward': results['evaluation']['std_reward'],
                    'success_rate': results['evaluation']['success_rate'],
                    'mean_length': results['evaluation']['mean_length']
                }
            else:
                report['comparison'][algorithm] = {'error': results['error']}
        
        # Save report
        filename = f"results/comparison_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(filename, 'w') as f:
            json.dump(report, f, indent=2)
        
        logger.info(f"Comparison report saved to {filename}")
    
    def plot_training_curves(self, results: Dict[str, Any], save_path: str = None):
        """Plot training curves for visualization."""
        # This would be implemented to plot training progress
        # For now, just log the intention
        logger.info("Training curve plotting not implemented yet")


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description='Train TEDD RL agents')
    parser.add_argument('--algorithm', type=str, default='PPO',
                       choices=['PPO', 'SAC', 'TD3'],
                       help='RL algorithm to use')
    parser.add_argument('--timesteps', type=int, default=100000,
                       help='Total training timesteps')
    parser.add_argument('--eval-episodes', type=int, default=10,
                       help='Number of evaluation episodes')
    parser.add_argument('--compare', action='store_true',
                       help='Compare multiple algorithms')
    parser.add_argument('--sweep', action='store_true',
                       help='Perform hyperparameter sweep')
    
    args = parser.parse_args()
    
    # Configure logging
    logger.add("logs/training.log", rotation="1 day", retention="7 days")
    
    # Default configurations
    env_config = {
        'world_size': (100.0, 100.0, 50.0),
        'max_speed': 10.0,
        'max_angular_velocity': 2.0,
        'obstacle_density': 0.1,
        'wind_enabled': True
    }
    
    training_config = {
        'total_timesteps': args.timesteps,
        'eval_freq': 10000,
        'save_freq': 50000,
        'eval_episodes': args.eval_episodes
    }
    
    # Create training manager
    manager = RLTrainingManager({})
    
    if args.compare:
        # Compare multiple algorithms
        algorithms = ['PPO', 'SAC', 'TD3']
        results = manager.compare_algorithms(algorithms, env_config, training_config)
        
    elif args.sweep:
        # Perform hyperparameter sweep
        param_grid = {
            'learning_rate': [1e-4, 3e-4, 1e-3],
            'gamma': [0.95, 0.99, 0.995],
            'total_timesteps': [50000, 100000]
        }
        results = manager.hyperparameter_sweep(args.algorithm, env_config, param_grid)
        
    else:
        # Train single algorithm
        results = manager.train_agent(args.algorithm, env_config, training_config)
    
    logger.info("Training completed successfully")


if __name__ == "__main__":
    main()
