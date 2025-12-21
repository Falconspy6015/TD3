#!/usr/bin/env python3
"""
Heuristic Data Collection Script for Imitation Learning

Generates a "human-like" driving dataset using a rule-based controller.
The robot drives like a differential-drive robot (no strafing).

Usage:
    ros2 run bots collect_heuristic_data
"""

import os
import sys
import time
import threading
import numpy as np
import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node

from bots.td3_rl.gazebo_env import GazeboEnv
from bots.td3_rl.save_replay_buffer import save_replay_buffer


class NumpyReplayBuffer:
    """
    Replay buffer using pre-allocated numpy arrays.
    Compatible with save_replay_buffer.py which expects a .storage dict.
    """
    def __init__(self, max_size, state_dim, action_dim):
        self.max_size = max_size
        self.ptr = 0
        self.size = 0
        
        # Pre-allocate numpy arrays
        self.storage = {
            'states': np.zeros((max_size, state_dim), dtype=np.float32),
            'actions': np.zeros((max_size, action_dim), dtype=np.float32),
            'rewards': np.zeros((max_size, 1), dtype=np.float32),
            'dones': np.zeros((max_size, 1), dtype=np.float32),
            'next_states': np.zeros((max_size, state_dim), dtype=np.float32),
        }
    
    def add(self, state, action, reward, done, next_state):
        """Add a transition to the buffer."""
        self.storage['states'][self.ptr] = state
        self.storage['actions'][self.ptr] = action
        self.storage['rewards'][self.ptr] = reward
        self.storage['dones'][self.ptr] = float(done)
        self.storage['next_states'][self.ptr] = next_state
        
        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)


class HeuristicController:
    """
    Human-like driving controller.
    Mimics differential drive behavior (no strafing).
    """
    
    def __init__(self):
        # Thresholds
        self.obstacle_threshold = 0.6  # meters
        self.alignment_threshold = 0.15  # radians (~8.5 degrees)
        
        # Speeds
        self.forward_speed = 0.5
        self.rotation_speed = 0.6
        self.correction_gain = 0.3
        
        # Noise for diversity
        self.noise_linear = 0.05
        self.noise_angular = 0.1
    
    def get_action(self, state):
        """
        Compute action based on current state.
        
        State layout:
            0-19: Lidar scans
            20: Distance to goal
            21: Theta to goal (angle difference)
            22-24: Previous actions
        
        Returns:
            action: [linear_x, linear_y, angular_z]
            linear_y is always 0.0 (no strafing)
        """
        lidar = state[:20]
        distance_to_goal = state[20]
        theta_to_goal = state[21]
        
        min_lidar = np.min(lidar)
        
        # Initialize action: [linear_x, linear_y, angular_z]
        linear_x = 0.0
        linear_y = 0.0  # ALWAYS 0 - no strafing
        angular_z = 0.0
        
        # Priority 1: Obstacle Avoidance
        if min_lidar < self.obstacle_threshold:
            # Find which side has more space
            left_scans = lidar[:10]
            right_scans = lidar[10:]
            
            left_space = np.mean(left_scans)
            right_space = np.mean(right_scans)
            
            # Rotate away from obstacle
            if left_space > right_space:
                angular_z = self.rotation_speed  # Turn left
            else:
                angular_z = -self.rotation_speed  # Turn right
            
            # Small backward motion if very close
            if min_lidar < 0.35:
                linear_x = -0.2
        
        # Priority 2: Goal Seeking (only if no immediate obstacle)
        else:
            # Check alignment with goal
            if abs(theta_to_goal) > self.alignment_threshold:
                # Rotate in place to face the goal
                # Proportional control for smoother rotation
                angular_z = np.clip(theta_to_goal * 1.5, -self.rotation_speed, self.rotation_speed)
                linear_x = 0.0  # Don't move forward while rotating
            else:
                # Aligned - move forward with small heading correction
                linear_x = self.forward_speed
                angular_z = theta_to_goal * self.correction_gain  # Small correction
        
        # Add noise for dataset diversity (but keep linear_y = 0)
        linear_x += np.random.uniform(-self.noise_linear, self.noise_linear)
        angular_z += np.random.uniform(-self.noise_angular, self.noise_angular)
        
        # Clip to valid ranges
        linear_x = np.clip(linear_x, -0.5, 1.0)
        angular_z = np.clip(angular_z, -1.0, 1.0)
        
        return np.array([linear_x, linear_y, angular_z], dtype=np.float32)


class DataCollectorNode(Node):
    """ROS 2 Node for heuristic data collection."""
    
    def __init__(self):
        super().__init__('heuristic_data_collector')
        self.get_logger().info("Initializing Heuristic Data Collector...")
        
        # Parameters
        self.declare_parameter('max_timesteps', 50000)
        self.declare_parameter('environment_dim', 20)
        self.declare_parameter('save_path', '')
        
        self.max_timesteps = self.get_parameter('max_timesteps').value
        self.environment_dim = self.get_parameter('environment_dim').value
        save_path = self.get_parameter('save_path').value
        
        # Use td3_rl source directory for saving results
        if not save_path:
            td3_rl_path = os.path.dirname(os.path.abspath(__file__))
            # Handle installed vs source paths
            if 'install' in td3_rl_path:
                # Use source path instead
                save_path = '/home/dark/ros2_ws/src/bots/bots/td3_rl/results'
            else:
                save_path = os.path.join(td3_rl_path, 'results')
        self.save_path = save_path
        os.makedirs(self.save_path, exist_ok=True)
        
        self.get_logger().info(f"Max timesteps: {self.max_timesteps}")
        self.get_logger().info(f"Save path: {self.save_path}")
        
        # State and action dimensions
        self.state_dim = self.environment_dim + 5  # 20 lidar + 5 robot state
        self.action_dim = 3  # [linear_x, linear_y, angular_z]
        
        # Initialize buffer and controller
        self.buffer = NumpyReplayBuffer(self.max_timesteps, self.state_dim, self.action_dim)
        self.controller = HeuristicController()
        
    def initialize_and_run(self):
        """Initialize environment with executor and run collection."""
        # Initialize environment
        self.env = GazeboEnv(self.environment_dim)
        
        # Setup executor
        executor = MultiThreadedExecutor()
        executor.add_node(self.env)
        executor.add_node(self)
        
        # Start spinning in background
        spin_thread = threading.Thread(target=executor.spin, daemon=True)
        spin_thread.start()
        
        self.get_logger().info("Waiting for Gazebo to stabilize...")
        time.sleep(5)
        
        # NOW initialize difficulty (this calls ROS services)
        self.env.set_difficulty(0.0)
        
        time.sleep(2)
        
        self.get_logger().info("Starting data collection...")
        self.collect_data()
    
    def collect_data(self):
        """Main data collection loop."""
        timestep = 0
        episode = 0
        episode_reward = 0
        episode_steps = 0
        
        start_time = time.time()
        
        try:
            state = self.env.reset()
            
            while timestep < self.max_timesteps:
                # Get action from heuristic controller
                action = self.controller.get_action(state)
                
                # Step environment
                next_state, reward, done, target, executed_action = self.env.step(action)
                
                # Store transition
                self.buffer.add(state, executed_action, reward, done, next_state)
                
                episode_reward += reward
                episode_steps += 1
                timestep += 1
                
                # Progress logging
                if timestep % 1000 == 0:
                    elapsed = time.time() - start_time
                    rate = timestep / elapsed
                    remaining = (self.max_timesteps - timestep) / rate if rate > 0 else 0
                    
                    self.get_logger().info(
                        f"Timestep {timestep}/{self.max_timesteps} | "
                        f"Episode {episode} | "
                        f"Buffer: {self.buffer.size} | "
                        f"Rate: {rate:.1f} steps/s | "
                        f"ETA: {remaining/60:.1f} min"
                    )
                
                # Episode ended
                if done:
                    self.get_logger().info(
                        f"Episode {episode} finished: "
                        f"steps={episode_steps}, reward={episode_reward:.2f}, "
                        f"goal_reached={target}"
                    )
                    
                    state = self.env.reset()
                    episode += 1
                    episode_reward = 0
                    episode_steps = 0
                else:
                    state = next_state
            
            # Collection complete - save buffer
            self.get_logger().info("\n" + "="*60)
            self.get_logger().info("DATA COLLECTION COMPLETE")
            self.get_logger().info(f"Total timesteps: {timestep}")
            self.get_logger().info(f"Total episodes: {episode}")
            self.get_logger().info(f"Buffer size: {self.buffer.size}")
            self.get_logger().info("="*60)
            
            # Save the buffer
            self.get_logger().info(f"Saving buffer to {self.save_path}...")
            save_replay_buffer(self.buffer, self.save_path)
            self.get_logger().info("Buffer saved successfully!")
            
        except KeyboardInterrupt:
            self.get_logger().warn("Interrupted by user. Saving collected data...")
            if self.buffer.size > 0:
                save_replay_buffer(self.buffer, self.save_path)
                self.get_logger().info(f"Saved {self.buffer.size} transitions.")
            
        except Exception as e:
            self.get_logger().error(f"Error during collection: {e}")
            if self.buffer.size > 0:
                self.get_logger().info("Attempting to save partial data...")
                save_replay_buffer(self.buffer, self.save_path)
            raise


def main(args=None):
    rclpy.init(args=args)
    
    try:
        node = DataCollectorNode()
        node.initialize_and_run()
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        rclpy.shutdown()
        return 1
    
    # Node handles its own spinning, just wait
    try:
        while rclpy.ok():
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        rclpy.shutdown()
    
    return 0


if __name__ == '__main__':
    sys.exit(main())
