# DreamerV1 — World Model Reinforcement Learning on Highway-v0

A from-scratch PyTorch implementation of the **DreamerV1** world model agent applied to the `highway-v0` continuous control environment. The agent learns a latent world model from raw pixels and trains an Actor-Critic policy entirely through imagined rollouts inside the world model — never directly from the environment during policy updates.

**Course**: CSC 580 – Advanced Deep Learning, DePaul University

---

## Overview

DreamerV1 decouples environment interaction from policy learning. Instead of learning directly from environment rewards, the agent:

1. Learns a **World Model** that compresses visual observations into a compact latent space and predicts future states and rewards
2. Trains an **Actor-Critic** policy purely by imagining trajectories inside the latent world model

This makes learning significantly more sample-efficient than standard model-free RL methods.

---

## Architecture

### World Model (WDM)

| Component | Description |
|---|---|
| **CNN Encoder** | 4× strided Conv2D layers, maps 84×84 grayscale frame → 256-dim embedding |
| **RSSM** | Recurrent State Space Model with GRU deterministic state (h, 200-dim) + stochastic latent (z, 30-dim) |
| **Decoder** | Transposed Conv layers, reconstructs 84×84 frame from cat(h, z) with LayerNorm stabilization |
| **Reward Model** | MLP, predicts scalar reward from cat(h, z) |

The RSSM maintains two parallel distributions:
- **Posterior** `q(z | h, obs)` — when observations are available (training)
- **Prior** `p(z | h)` — for imagination rollouts (no observations needed)

### Actor-Critic

| Component | Description |
|---|---|
| **Actor** | MLP → Gaussian policy, squashed to [-1, 1] via tanh (throttle + steering) |
| **Critic** | MLP → value function V(s), trained with TD(λ) / λ-returns |

Policy is trained on imagined 15-step rollouts from latent states sampled from the replay buffer — the environment is never queried during policy updates.

---

## Training Pipeline

```
Phase 1 — Random data collection (3000 steps)
        ↓
Phase 2 — World Model pre-training (2000 steps on replay buffer)
        ↓
Phase 3 — Outer loop (100 iterations):
    ├── WDM update (50 steps): reconstruct frames, predict rewards, minimize KL
    ├── AC update (50 steps): imagine 15-step rollouts, update Actor & Critic
    └── Environment collection (300 steps): gather new experience with current policy
```

---

## Key Implementation Details

- **KL balancing** with free nats (3.0) to prevent posterior collapse
- **Truncated BPTT** — detach h but keep z for gradient flow through encoder
- **λ-returns** for critic targets (γ=0.99, λ=0.95)
- **Sequence replay buffer** with episode-level storage and random chunk sampling
- **LayerNorm** on decoder input to stabilize GRU hidden state magnitudes
- Fixed seed (42) for reproducibility across Colab session resets

---

## Environment

| Setting | Value |
|---|---|
| Environment | `highway-v0` (highway-env) |
| Observation | Grayscale 84×84 pixels |
| Action space | Continuous (throttle + steering) |
| Lanes | 4 |
| Vehicles | 15 |
| Episode length | 40 seconds |
| Rewards | High speed (+0.4), right lane (+0.1), collision (−5) |

---

## Evaluation Metrics

| Metric | What it measures |
|---|---|
| Reconstruction MSE | Pixel-level world model accuracy (1-step posterior) |
| Reward MAE (k-step) | Reward prediction error over K imagined steps |
| Mean Imagined Return | Expected cumulative reward under the learned policy |
| Actor Loss | Policy gradient signal from imagined rollouts |
| Critic Loss | TD(λ) MSE between predicted and target values |
| KL Divergence | Posterior vs prior latent distribution gap |

Evaluated over 30 trajectories with K=15 rollout steps.

---

## Outputs

| File | Description |
|---|---|
| `wdm.pt` | Saved world model weights |
| `actor.pt` | Saved actor weights |
| `critic.pt` | Saved critic weights |
| `training_summary.png` | 6-panel training curves (recon, reward, KL, actor, critic, return) |
| `reconstruction_grid.png` | Ground truth vs reconstructed frames (posterior) |
| `reward_trajectory_comparison.png` | Imagined vs real reward over K steps |

---

## Tech Stack

| Category | Tools |
|---|---|
| Deep Learning | PyTorch (nn, distributions, Adam) |
| RL Environment | gymnasium, highway-env |
| Image Processing | OpenCV, PIL |
| Visualization | Matplotlib |
| Environment | Google Colab (GPU), Python 3.x |

---

## How to Run

1. Clone this repository
   ```bash
   git clone https://github.com/<your-username>/dreamerv1-highway.git
   cd dreamerv1-highway
   ```

2. Install dependencies
   ```bash
   pip install gymnasium highway-env opencv-python-headless matplotlib torch
   ```

3. Open `CSC_580_Final_proj.ipynb` in Google Colab (GPU runtime recommended) and run all cells

> Training takes approximately 2–4 hours on a GPU. The outer loop runs 100 iterations with world model and actor-critic updates interleaved with environment collection.

---

## References

- Hafner et al., [Dream to Control: Learning Behaviors by Latent Imagination](https://arxiv.org/abs/1912.01603) (DreamerV1, 2019)
- Leurent, [An Environment for Autonomous Driving Decision-Making](https://github.com/eleurent/highway-env) (highway-env)

---

## Author

**Bhuvanesh Kantamuneni** — DePaul University, MS Artificial Intelligence
