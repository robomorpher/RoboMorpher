<h1 align="center">RoboMorpher: Scaling Robot Morphology Representations for Cross-Embodiment Action Prediction</h1>

<p align="center">
<a href="https://arxiv.org/abs/2611.24816">[Paper]</a>
<a href="https://robomorpher.github.io/">[Project Page]</a>
<a href="https://github.com/XPolicyLab/XPolicyLab/policy/RoboMorpher">[Code (XPolicyLab)]</a>
<a href="https://github.com/robomorpher/EmbodiBench">[EmbodiBench]</a>
</p>

<p align="center">
Wenwei Lin<sup>*</sup>, Yan Qin<sup>*</sup>, Weiliang Deng<sup>*</sup>, Zixuan Li<sup>*</sup>, Kaixuan Wang<sup>*</sup>, Zanxin Chen, Yue Chen, Tianshuo Yang, Junting Chen, Zhixuan Liang, Yao Mu, Ximin Lyu, Renjing Xu, Ping Luo<sup>†</sup>, Tianxing Chen<sup>†</sup>
</p>

<p align="center">
<sup>*</sup>Equal contribution &nbsp; <sup>†</sup>Corresponding authors<br>
<strong>Contributor:</strong> RoboMorpher Team
</p>

RoboMorpher learns to predict joint actions across robots with different kinematics. MorphGen generates robot chains and samples their configurations. A morphology-conditioned tokenizer learns from 40 million morphology–state pairs by reconstructing joint angles and link poses. The VLA policy freezes this tokenizer, predicts discrete action tokens from images, language and robot state, and refines the decoded trajectory in continuous space.

![RoboMorpher architecture showing MorphGen, morphology-conditioned tokenization and discrete-to-continuous action prediction](https://robomorpher.github.io/assets/architecture-animated.svg)

This standalone repository includes tokenizer and policy training, native HDF5 conversion, and a WebSocket server and client. For benchmark rollouts in an XPolicyLab workspace, run the adapter from `XPolicyLab/policy/RoboMorpher/`.

## Installation

Run these commands from the RoboMorpher repository root. The installer uses the active environment and clones [MorphGen](https://github.com/robomorpher/MorphGen) into `robomorpher/third_party/MorphGen/` if needed. It installs PyTorch 2.8.0 with CUDA 12.8 when PyTorch is missing and builds FlashAttention against the installed PyTorch.

```bash
conda create -n RoboMorpher python=3.10 -y
conda activate RoboMorpher
bash install.sh
```

Set `TRAIN_PYTHON` to use a specific interpreter. To check the MorphGen checkout, installed versions and model imports, run `bash install.sh --check`. [Pinned dependencies](robomorpher/requirements.txt)

## Model assets

Download Qwen3-VL-4B-Instruct for policy training and inference. The script saves the backbone and processor in `robomorpher/pretrained/vlm/Qwen3-VL-4B-Instruct/`. Set `HF_ENDPOINT` to use a Hugging Face mirror.

```bash
bash scripts/download_qwen3_vl_4b_instruct.sh
```

## Training

### Stage 1: Tokenizer Pretraining

#### Generate tokenizer data

The MorphGen checkout in `robomorpher/third_party/MorphGen/` creates **40,000,000 robot URDFs and one joint state per URDF**, yielding 40,000,000 rows. From the standalone RoboMorpher root, run the generator with eight CPU workers and a new output directory.

```bash
bash scripts/generate_tokenizer_data.sh \
  --output-dir ./data/tokenizer/lazy_data/morphgen_40m --workers 8
```

The explicit count options are `--num-robots 40000000 --states-per-robot 1`. For a small check with the same one-state-per-robot recipe, generate twelve URDFs and twelve rows.

```bash
bash scripts/generate_tokenizer_data.sh \
  --output-dir ./data/tokenizer/lazy_data/morphgen_demo \
  --num-robots 12 --states-per-robot 1 --seed 42 --workers 1
```

Each state samples joint angles independently and uniformly within the URDF limits. Forward kinematics provides the link poses. The original 40M tokenizer corpus used home-pose and cuRobo IK sampling. The manifest beside each Zarr shard stores the URDF and row range for each robot. Generation finishes by writing `index.json`. [Generator launcher](scripts/generate_tokenizer_data.sh)

RoboMorpher’s installer includes the CPU dependencies for generation. It pins NumPy, SciPy, transforms3d and PyYAML to the same versions as MorphGen, and installs Zarr 2 and numcodecs to write the tokenizer corpus. The launcher uses `python3` by default. Set `TRAIN_PYTHON` to select another interpreter. To generate data with another MorphGen checkout, set `MORPHGEN_ROOT` to its root. For MorphGen’s own CLI examples, first run `cd robomorpher/third_party/MorphGen`.

#### Pretrain the tokenizer

Train the tokenizer on MorphGen morphology–state pairs. It learns action codes by reconstructing joint angles and link poses. This stage uses the MorphGen corpus independently of the benchmark demonstrations. If you already have a trained RoboMorpher tokenizer, continue with the [policy workflow](#stage-2-vla-policy-training).

Train on the [generated 40M corpus](#generate-tokenizer-data) by pointing `train_data_dir` to its directory containing `index.json`.

```bash
NUM_GPUS=8 bash scripts/train.sh tokenizer robomorpher \
  train_data_dir=./data/tokenizer/lazy_data/morphgen_40m
```

To use the original home-pose and cuRobo IK corpus, mount it at `data/tokenizer/lazy_data/home_pose_ik_40m/` and omit the `train_data_dir` override. Existing corpora can also be used in place by passing their directory as `train_data_dir`.

The default tokenizer recipe, `robomorpher`, trains for 300 epochs and saves the final checkpoint at `robomorpher/pretrained/tokenizer/robomorpher/epoch_300.pt`. Set `save_path` to choose another directory. [Tokenizer configuration](robomorpher/config/tokenizer/robomorpher.yaml)

To resume Stage 1, set `vqvae_model.load_dir` to the tokenizer checkpoint. If PyTorch 2.8 reports an unsupported pickle opcode for an older checkpoint you created or trust, prefix that training command with `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`. This enables full pickle deserialization for that run.

### Stage 2: VLA Policy Training

#### Prepare policy data

The converters read native benchmark HDF5 trajectories and robot URDFs. Place the benchmark checkouts under a common parent with RoboMorpher, or set `ROBOTWIN_ROOT` and `EMBODIBENCH_ROOT` to their locations.

```text
<workspace>/
├── RoboTwin/
│   ├── data/
│   └── assets/embodiments/
├── EmbodiBench/
│   ├── data/
│   └── MorphGen/embodiments/
└── RoboMorpher/
```

The preprocessing command takes `<bench> [<ckpt_name> [<action_type>]]` and converts every episode in the selected input into `data/<bench>-<ckpt_name>-<action_type>/`. Choose `RoboTwin` or `EmbodiBench`. The defaults are `vla_robomorpher` and `joint`. The following commands export the full input for each benchmark.

```bash
bash scripts/process_data.sh RoboTwin
bash scripts/process_data.sh EmbodiBench vla_robomorpher joint
```

Each arm in the LeRobot v3 export has seven joint slots and one gripper slot. The validity mask identifies real joints. The export preserves the native action/state alignment, robot morphology features and policy cameras.

Use `ROBOMORPHER_RAW_DATA` to select a raw collection and `EXPORT_DATA_PATH` to override the output directory. At the benchmark root, EmbodiBench exports all collections under every task. If two collections reuse a trajectory, each collection contributes its own episode entry. To select one collection family across tasks, set `ROBOMORPHER_COLLECTION_CONFIG` to its name. The converter pairs episodes with robots using the collection’s `seen_embodiment.txt`. It looks up `project_name` in `collection_settings.json` or `env_cfg/task_config/<collection>.yml` to find the MorphGen URDF family.

#### Train the policy

Prepare the [benchmark demonstrations](#prepare-policy-data) and [Qwen backbone](#model-assets). The policy loads the tokenizer through `action_tokenizer.checkpoint` and freezes its weights. It learns to predict action codes from images, language and robot state, then refines the decoded trajectory into continuous joint commands.

For policy training, use `<bench> <ckpt_name> <action_type> <seed>`, followed by an optional comma-separated GPU list. Use the dataset name from preprocessing. The training seed and GPU both default to `0`. The default policy recipe is `vla_robomorpher`. It loads `robomorpher/pretrained/tokenizer/robomorpher/epoch_300.pt` from [tokenizer pretraining](#pretrain-the-tokenizer).

```bash
bash scripts/train.sh RoboTwin vla_robomorpher joint 0 0
bash scripts/train.sh EmbodiBench vla_robomorpher joint 0 0,1
```

The RoboTwin example reads `data/RoboTwin-vla_robomorpher-joint/` and writes to `checkpoints/RoboTwin-vla_robomorpher-joint-0/`. In general, checkpoints go under `checkpoints/<bench>-<ckpt_name>-<action_type>-<seed>/`. Append `action_tokenizer.checkpoint=/path/to/epoch_300.pt` to use a different tokenizer. Additional YAML overrides such as `trainer.batch_size=8` go after the GPU list. To launch a policy recipe directly, use `bash scripts/train.sh policy [<config>] [key=value ...]` and set `trainer.output_dir` for the run. [Policy configuration](robomorpher/config/policy/vla_robomorpher.yaml)

## Serve a trained policy

For an existing run, use the tokenizer that was frozen during policy training. Keep the policy weight file and its matching `_meta.pt` together. The RoboTwin example reads the policy checkpoint and training-set action statistics from the repository root.

```text
checkpoints/RoboTwin-vla_robomorpher-joint-0/
├── checkpoint_manifest.json
└── checkpoints/
    ├── steps_30000_pytorch_model.pt
    └── steps_30000_meta.pt

data/RoboTwin-vla_robomorpher-joint/meta/stats_masked.json
```

Resolve the RoboTwin checkpoint, then start the server on GPU 0.

```bash
bash scripts/serve.sh vla_robomorpher --bench RoboTwin --dry-run
bash scripts/serve.sh vla_robomorpher --bench RoboTwin --gpu 0 --port 8000
```

The dry run prints the selected weights, training step and cameras. A run directory or an individual weight file can also be passed as the first argument.

The client sends three RGB images, a language instruction and the robot state. Supply each arm’s joint angles in the same order as its URDF joint names, and one gripper value in `[0, 1]`. Send both URDF paths as strings pointing to files readable on the **server**. The following example uses values supplied by your environment.

```python
from deployment.client import Client

obs = {
    "instruction": "Pick up the cup.",
    "vision": {
        "cam_high": {"color": head_rgb},
        "cam_left_wrist": {"color": left_wrist_rgb},
        "cam_right_wrist": {"color": right_wrist_rgb},
    },
    "state": {
        "left_arm_joint_state": left_joints,
        "left_ee_joint_state": [left_gripper],
        "right_arm_joint_state": right_joints,
        "right_ee_joint_state": [right_gripper],
    },
    "robot": {
        "urdf_paths": [left_urdf_path, right_urdf_path],
        "joint_names": [left_joint_names, right_joint_names],
    },
}

with Client("ws://localhost:8000") as client:
    client.reset()
    client.update_obs(obs)
    action = client.get_action()[0]
```

Each call to `get_action()` returns one joint-and-gripper action with the same four keys as `state`. Send the latest observation as the environment advances. The released configuration executes 50 action rows before the next prediction. Call `reset()` when starting a new episode. [Client implementation](deployment/client.py) · [Policy interface](deployment/policy.py)

## Acknowledgements

RoboMorpher builds on [StarVLA](https://github.com/starVLA/starVLA), [Discrete Forcing](https://github.com/Jbo-Wang/discrete_forcing), [LeRobot](https://github.com/huggingface/lerobot) and [XPolicyLab](https://github.com/XPolicyLab/XPolicyLab).

## Citation

```bibtex
@misc{lin2026robomorpher,
  title         = {{RoboMorpher}: Scaling Robot Morphology Representations for Cross-Embodiment Action Prediction},
  author        = {Wenwei Lin and Yan Qin and Weiliang Deng and Zixuan Li and Kaixuan Wang and Zanxin Chen and Yue Chen and Tianshuo Yang and Junting Chen and Zhixuan Liang and Yao Mu and Ximin Lyu and Renjing Xu and Ping Luo and Tianxing Chen},
  year          = {2026},
  eprint        = {2611.24816},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2611.24816}
}
```
