# GPU Training Options

Since you're training on CPU, here are ways to speed up using online GPUs:

## Option 1: Record Experience Locally → Train on GPU (RECOMMENDED)

This is the best approach because Gazebo simulation stays local, only PyTorch training goes to GPU.

### Step 1: Add experience recording to your code
```python
# In train_td3.py, after the training loop, save replay buffer
np.savez_compressed(
    os.path.join(self.results_path, "replay_buffer.npz"),
    states=self.replay_buffer.storage['states'][:self.replay_buffer.size],
    actions=self.replay_buffer.storage['actions'][:self.replay_buffer.size],
    rewards=self.replay_buffer.storage['rewards'][:self.replay_buffer.size],
    dones=self.replay_buffer.storage['dones'][:self.replay_buffer.size],
    next_states=self.replay_buffer.storage['next_states'][:self.replay_buffer.size]
)
```

### Step 2: Create GPU training script
Upload `replay_buffer.npz` to Google Colab (free GPU) and train purely on recorded experience.

---

## Option 2: Google Colab with Headless Gazebo

You can run Gazebo headless on Colab, but it's complex to set up ROS2 + Gazebo in Colab.

**Pros**: Free GPU (Tesla T4)
**Cons**: Setup takes 30+ minutes, session limits (12 hours)

---

## Option 3: Cheap Cloud GPU

**Lambda Labs**: $0.50/hour for RTX 6000 Ada
**Paperspace**: $0.76/hour for A4000

1. Spin up instance with Ubuntu 22.04
2. Install ROS2 Humble + Gazebo + PyTorch GPU
3. Copy your code and run training
4. Download models when done

---

## Immediate Speed Gains (No GPU Needed)

Already implemented:
- ✓ Smaller networks (256/128 vs 800/600)
- ✓ Action repeat (2x)
- ✓ Larger batches (256)
- ✓ Early stopping (saves ~50% time)

**Estimated speedup**: 5-10x faster than original settings

---

## Current Training Speed Estimate

With your settings:
- CPU training: ~50-100 timesteps/sec
- GPU training: ~500-1000 timesteps/sec (10x faster)
- **500k timesteps on CPU**: ~2-3 hours
- **500k timesteps on GPU**: ~15-20 minutes

**Your current optimizations make CPU training feasible!**
