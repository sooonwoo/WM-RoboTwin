# Developing World Models for RoboTwin

### Task1: Developing a Generative World Model
> **Objective.** Developing a generative world model that can simulate 50 dual-arm manipulation tasks with high visual qualtiy, fine-tuning Wan 2.2 (5B) on the RoboTwin2.0 dataset

#### Result
* EWMScore improves by 41% over the vanilla Wan2.2 baseline (0.433 → 0.611).

| Model | EWMScore_P | Visual Quality | Motion Quality | Content Consistency | Physics Adherence | 3D Accuracy | Controllability |
|-------|----------:|----------:|----------:|----------:|----------:|----------:|----------:|
| Fine-tuned Wan2.2 TI2V-5B + SeedVR2-7B | **0.611** | **0.568** | **0.448** | 0.632 | 0.593 | **0.923** | **0.503** |
| Fine-tuned Wan2.2 TI2V-5B | 0.605 | 0.564 | 0.437 | 0.639 | **0.614** | 0.899 | 0.479 |
| Baseline Wan2.2 TI2V-5B | 0.433 | 0.355 | 0.374 | 0.517 | 0.194 | 0.770 | 0.389 |

#### Examples

<table>
  <tr>
    <td><strong>GT</strong></td>
    <td><a href="./artifacts/gt0.mp4"><img src="./artifacts/gt0.gif" width="200" alt="GT example 0"></a></td>
    <td><a href="./artifacts/gt1.mp4"><img src="./artifacts/gt1.gif" width="200" alt="GT example 1"></a></td>
    <td><a href="./artifacts/gt2.mp4"><img src="./artifacts/gt2.gif" width="200" alt="GT example 2"></a></td>
  </tr>
  <tr>
    <td><strong>Pred</strong></td>
    <td><a href="./artifacts/pred0.mp4"><img src="./artifacts/pred0.gif" width="200" alt="Pred example 0"></a></td>
    <td><a href="./artifacts/pred1.mp4"><img src="./artifacts/pred1.gif" width="200" alt="Pred example 1"></a></td>
    <td><a href="./artifacts/pred2.mp4"><img src="./artifacts/pred2.gif" width="200" alt="Pred example 2"></a></td>
  </tr>
</table>


### Task2: Developing a World Action Model
> Developed a World Action Model that enables scalable synthetic data generation, successfully training a VLA($\pi_{0.5}$) on generated data.
<!-- > Demonstrate the world model's viability as a scalable data engine by training a $\pi_{0.5}$ policy on the generated data. -->

#### Examples

<table>
  <tr>
    <th></th>
    <th>GT</th>
    <th>Pred</th>
  </tr>
  <tr>
    <td><strong>Video</strong></td>
    <td><a href="./artifacts/task2_adjust_bottle_robo_episode32_cam_high.mp4"><img src="./artifacts/task2_adjust_bottle_robo_episode32_cam_high.gif" width="320" alt="Task2 GT video preview"></a></td>
    <td><a href="./artifacts/task2_adjust_bottle_wm_gen_episode32.mp4"><img src="./artifacts/task2_adjust_bottle_wm_gen_episode32.gif" width="320" alt="Task2 Pred video preview"></a></td>
  </tr>
  <tr>
    <td><strong>Action value</strong></td>
    <td colspan="2"><img src="./artifacts/task2_adjust_bottle_action_episode32_right_arm.png" width="720"></td>
  </tr>
</table>

Code will be released!

#### Reference
1. RoboTwin 2.0: A Scalable Data Generator and Benchmark with Strong Domain Randomization for Robust Bimanual Robotic Manipulation [[paper](https://arxiv.org/abs/2506.18088)] [[code](https://github.com/RoboTwin-Platform/RoboTwin)]
2. WorldArena: A Unified Benchmark for Evaluating Perception and Functional Utility of Embodied World Models [[paper](https://arxiv.org/abs/2602.08971)] [[code](https://github.com/tsinghua-fib-lab/WorldArena)]
3. Wan: Open and Advanced Large-Scale Video Generative Models [[paper](https://arxiv.org/abs/2503.20314)] [[code](https://github.com/Wan-Video/Wan2.2)]
4. IRASim: A Fine-Grained World Model for Robot Manipulation [[paper](https://arxiv.org/abs/2406.14540)] [[code](https://github.com/bytedance/IRASim)]
5. DreamZero: World Action Models are Zero-shot Policies [[paper](https://arxiv.org/abs/2602.15922)] [[code](https://github.com/dreamzero0/dreamzero)]
6. SeedVR2: One-Step Video Restoration via Diffusion Adversarial Post-Training [[paper](https://arxiv.org/abs/2506.05301)] [[code](https://github.com/IceClear/SeedVR2)]
7. Beyond the Golden Data: Resolving the Motion-Vision Quality Dilemma via Timestep Selective Training [[paper](https://arxiv.org/abs/2603.25527)]
8. VideoJAM: Joint Appearance-Motion Representations for Enhanced Motion Generation in Video Models [[paper](https://arxiv.org/abs/2502.02492)]
