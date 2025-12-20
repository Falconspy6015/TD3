#!/usr/bin/env python3
"""
Helper script to save replay buffer from training for offline GPU training.

Usage:
    Add this code to your train_td3.py at the end of train_loop() method:

    # Save replay buffer for GPU training
    from save_replay_buffer import save_replay_buffer
    save_replay_buffer(self.replay_buffer, self.results_path)
"""

import numpy as np
import os


def save_replay_buffer(replay_buffer, save_path):
    """
    Save replay buffer to compressed numpy file for offline training.
    
    Args:
        replay_buffer: ReplayBuffer instance
        save_path: Directory to save the buffer
    """
    size = replay_buffer.size
    
    if size == 0:
        print("Warning: Replay buffer is empty, nothing to save")
        return
    
    # Extract data up to current size
    states = replay_buffer.storage['states'][:size]
    actions = replay_buffer.storage['actions'][:size]
    rewards = replay_buffer.storage['rewards'][:size]
    dones = replay_buffer.storage['dones'][:size]
    next_states = replay_buffer.storage['next_states'][:size]
    
    # Save to compressed file
    output_file = os.path.join(save_path, "replay_buffer.npz")
    np.savez_compressed(
        output_file,
        states=states,
        actions=actions,
        rewards=rewards,
        dones=dones,
        next_states=next_states
    )
    
    file_size = os.path.getsize(output_file) / 1e6
    print(f"\n{'='*60}")
    print(f"Replay buffer saved successfully!")
    print(f"  Location: {output_file}")
    print(f"  Size: {size} transitions")
    print(f"  File size: {file_size:.2f} MB")
    print(f"  Ready for GPU training in Colab!")
    print(f"{'='*60}\n")
    
    return output_file


def load_replay_buffer(file_path):
    """
    Load replay buffer from file (for testing purposes).
    
    Args:
        file_path: Path to the .npz file
        
    Returns:
        Dictionary with states, actions, rewards, dones, next_states
    """
    data = np.load(file_path)
    return {
        'states': data['states'],
        'actions': data['actions'],
        'rewards': data['rewards'],
        'dones': data['dones'],
        'next_states': data['next_states']
    }


if __name__ == "__main__":
    print("This is a helper module. Import it in your training script.")
    print("\nExample usage in train_td3.py:")
    print("=" * 60)
    print("""
# At the end of train_loop(), add:
except KeyboardInterrupt:
    self.get_logger().info("Training interrupted. Saving replay buffer...")
    from save_replay_buffer import save_replay_buffer
    save_replay_buffer(self.replay_buffer, self.results_path)
    
# Or after training completes:
self.get_logger().info("Training complete. Saving replay buffer...")
from save_replay_buffer import save_replay_buffer
save_replay_buffer(self.replay_buffer, self.results_path)
    """)
    print("=" * 60)
