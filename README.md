# Developing World Models for RoboTwin

### Setup
#### 1. Download code
```bash
git clone git@github.com:sooonwoo/WM-RoboTwin.git
```

#### 2. Install dependencies

```bash
cd WM-RoboTwin
conda create -n wa python=3.10 -y
conda activate wa
bash install_wa_pip.sh
```

#### 3. Download Wan 2.2 TI2V 5B

```bash
hf download Wan-AI/Wan2.2-TI2V-5B \
  --local-dir hf/ckpts/Wan2.2-TI2V-5B
```

#### 4. Download the dataset

```bash
hf download Soonwoo/RoboTwin2.0-data-upscaled \
  --repo-type dataset \
  --local-dir hf/data/train
```

### Training a Generative World Model (WM)
Fine-tune Wan 2.2 (5B) on RoboTwin2.0 to build a generative WM that, given an initial frame, a text instruction, and an action trajectory, generates high-quality videos of 50 dual-arm manipulation tasks.


```bash
cd WM-RoboTwin
export PYTHONPATH="$PWD/Wan2.2"
python -m data.compute_action_stats --kind state
python -m torch.distributed.run \
    --standalone \
    --nproc_per_node=8 \
    --module train.main \
    --mode action_input
```

#### Result
##### Generation Quality
* EWMScore improves 41% over the vanilla Wan2.2 baseline (0.433 → 0.611). See [WorldArena](https://github.com/tsinghua-fib-lab/WorldArena/tree/main/video_quality) for the evaluation setup.

| Model | EWMScore_P | Visual Quality | Motion Quality | Content Consistency | Physics Adherence | 3D Accuracy | Controllability |
|-------|----------:|----------:|----------:|----------:|----------:|----------:|----------:|
| Trained WM| **0.611** | **0.568** | **0.448** | 0.632 | 0.593 | **0.923** | **0.503** |
| Baseline (Wan2.2 TI2V-5B) | 0.433 | 0.355 | 0.374 | 0.517 | 0.194 | 0.770 | 0.389 |

* Examples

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

##### Data Engine
> Requires [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin) for VLA (π0.5) training and evaluation; this repo only generates the synthetic training samples.

* Test whether the WM can serve as a data engine: train VLA π0.5 on WM-generated samples and compare with training on real data.

| Training data | Task Success Ratio |
|---------------|--------------:|
| Real, 50 samples | 0.96 |
| Synthetic, 50 samples | **0.84** |


##### Policy Evaluator
> Requires [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin) for the trained policy (π0.5) and the simulator baseline; the WM only provides the rollout environment.

* Test whether the WM can serve as a policy evaluator by rolling out the trained policy (π0.5) inside the WM. The WM-based success ratio matches the RoboTwin simulator.

| Evaluator | Success Ratio |
|-----------|--------------:|
| Simulator | 0.96 |
| WM | **0.96** |


### Training a World Action Model (WAM)
- A WAM that autoregressively predicts action chunks jointly with future frames, following DreamZero.

```bash
python -m data.compute_action_stats --kind action --ar_chunked --latent_frames_per_chunk 5
python -m data.compute_action_stats --kind state  --ar_chunked --latent_frames_per_chunk 5

torchrun --standalone --nproc_per_node=8 -m train.main \
    --mode action_predict \
    --arch autoregressive \
    --latent_frames_per_chunk 5 \
    --resume_from /path/to/task1/final_model.pt \
    --no-strict_load --reset_lr_schedule
```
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


#### Reference
1. RoboTwin 2.0: A Scalable Data Generator and Benchmark with Strong Domain Randomization for Robust Bimanual Robotic Manipulation [[paper](https://arxiv.org/abs/2506.18088)] [[code](https://github.com/RoboTwin-Platform/RoboTwin)]
2. WorldArena: A Unified Benchmark for Evaluating Perception and Functional Utility of Embodied World Models [[paper](https://arxiv.org/abs/2602.08971)] [[code](https://github.com/tsinghua-fib-lab/WorldArena)]
3. Wan: Open and Advanced Large-Scale Video Generative Models [[code](https://github.com/Wan-Video/Wan2.2)]
4. DreamZero: World Action Models are Zero-shot Policies [[paper](https://arxiv.org/abs/2602.15922)] [[code](https://github.com/dreamzero0/dreamzero)]
5. SeedVR2: One-Step Video Restoration via Diffusion Adversarial Post-Training [[paper](https://arxiv.org/abs/2506.05301)] [[code](https://github.com/IceClear/SeedVR2)]
6. IRASim: A Fine-Grained World Model for Robot Manipulation [[paper](https://arxiv.org/abs/2406.14540)] [[code](https://github.com/bytedance/IRASim)]
7. Beyond the Golden Data: Resolving the Motion-Vision Quality Dilemma via Timestep Selective Training [[paper](https://arxiv.org/abs/2603.25527)]
8. VideoJAM: Joint Appearance-Motion Representations for Enhanced Motion Generation in Video Models [[paper](https://arxiv.org/abs/2502.02492)]
