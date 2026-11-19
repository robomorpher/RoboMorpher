"""Turn an observation into one joint-action row."""
from __future__ import annotations

import contextlib
import hashlib
from io import BytesIO
from pathlib import Path
from typing import Mapping

import numpy as np
import torch
from PIL import Image

from deployment.checkpoint import load_inference_model

_SIDES = ("left", "right")


def _image(value, name: str) -> Image.Image:
    if isinstance(value, Mapping):
        if "color" not in value:
            raise KeyError(f"{name} needs color")
        value = value["color"]
    if isinstance(value, (bytes, bytearray)):
        return Image.open(BytesIO(value)).convert("RGB")
    if isinstance(value, Image.Image):
        return value.convert("RGB")
    array = np.asarray(value)
    if array.ndim != 3 or array.shape[-1] < 3 or not array.size:
        raise ValueError(f"{name} must be an RGB image, got {array.shape}")
    array = array[..., :3]
    if np.issubdtype(array.dtype, np.floating):
        if float(np.nanmax(array)) <= 1.5:
            array = array * 255.0
        array = np.clip(array, 0, 255).astype(np.uint8)
    elif array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    return Image.fromarray(np.ascontiguousarray(array), mode="RGB")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Policy:
    """Loaded checkpoint. One inference fills a chunk; each call returns one row."""

    def __init__(self, checkpoint: str, *, device: str = "cuda"):
        model, config, metadata = load_inference_model(checkpoint, device=device)
        self.model = model
        self.config = config
        self.metadata = metadata
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA was requested but is unavailable")
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.camera_names = tuple(config.data.camera_names)
        self.max_joints = int(model.codec.max_num_joints)
        if int(model.codec.num_arms) != 2:
            raise ValueError("The policy server expects a dual-arm checkpoint")
        self.execute_horizon = int(getattr(model, "execute_horizon", model.action_horizon))
        if not 1 <= self.execute_horizon <= int(model.action_horizon):
            raise ValueError("execute_horizon must be within the action chunk")
        self._place()
        self._obs = {}
        self._queue = {}
        self._robot = None
        self._robot_key = None

    def _place(self):
        dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        for name, child in self.model.named_children():
            if name in {"codec", "state_tokenizer"}:
                child.to(device=self.device)
            else:
                child.to(device=self.device, dtype=dtype)
        self.model.requires_grad_(False).eval()
        self.model.codec.eval()

    def metadata_message(self) -> dict:
        image_size = self.config.data.get("obs_image_size")
        return {
            "action_type": "joint",
            "video_keys": list(self.camera_names),
            "image_size": [int(x) for x in image_size] if image_size is not None else None,
            "action_chunk_size": int(self.model.action_horizon),
            "execute_horizon": self.execute_horizon,
            "checkpoint": self.metadata["checkpoint"],
            "global_step": self.metadata["global_step"],
        }

    def reset(self):
        self._obs.clear()
        self._queue.clear()

    def update_obs(self, obs: Mapping):
        if not isinstance(obs, Mapping):
            raise ValueError("observation must be a mapping")
        env_idx = int(obs.get("env_idx", 0))
        self._obs[env_idx] = dict(obs)

    def get_action(self, env_idx: int = 0):
        env_idx = int(env_idx)
        queue = self._queue.get(env_idx)
        if not queue:
            if env_idx not in self._obs:
                raise ValueError(f"No observation for env_idx={env_idx}")
            self._queue[env_idx] = self._infer(self._obs[env_idx])
        return [self._queue[env_idx].pop(0)]

    def _robot_context(self, obs: Mapping):
        robot = obs.get("robot")
        if not isinstance(robot, Mapping):
            if self._robot is None:
                raise ValueError("observation.robot needs urdf_paths and joint_names")
            return self._robot
        paths = robot.get("urdf_paths")
        names = robot.get("joint_names")
        if not isinstance(paths, (list, tuple)) or not isinstance(names, (list, tuple)) or len(paths) != 2 or len(names) != 2:
            raise ValueError("robot.urdf_paths and robot.joint_names must each have two arms")
        resolved = [Path(path).expanduser().resolve(strict=True) for path in paths]
        signature = tuple((str(path), _sha256(path), tuple(map(str, arm))) for path, arm in zip(resolved, names))
        if signature == self._robot_key:
            return self._robot
        from utils.data.urdf_features import prepare_tokenizer_chain
        features = np.zeros((2, self.max_joints, 6), dtype=np.float32)
        mask = np.zeros((2, self.max_joints), dtype=bool)
        for arm, (path, joint_names) in enumerate(zip(resolved, names)):
            joint_names = [str(name) for name in joint_names]
            if len(set(joint_names)) != len(joint_names) or not 0 <= len(joint_names) <= self.max_joints:
                raise ValueError(f"Invalid arm {arm} joint names")
            if not joint_names:
                continue
            prepared = prepare_tokenizer_chain(path, joint_names, embed_arm_base=False)
            features[arm, :len(joint_names)] = prepared["features"]
            mask[arm, :len(joint_names)] = True
        if not mask.any():
            raise ValueError("At least one arm must have valid joints")
        self._robot_key = signature
        self._robot = {"urdf_features": features, "joint_valid_mask": mask, "arm_valid_mask": mask.any(-1)}
        return self._robot

    def _example(self, obs: Mapping):
        context = self._robot_context(obs)
        state, vision = obs.get("state"), obs.get("vision")
        if not isinstance(state, Mapping) or not isinstance(vision, Mapping):
            raise ValueError("observation needs state and vision")
        mask = np.asarray(context["joint_valid_mask"], dtype=bool)
        angles = np.zeros((2, self.max_joints), dtype=np.float32)
        gripper = np.zeros((2,), dtype=np.float32)
        for arm, side in enumerate(_SIDES):
            count = int(mask[arm].sum())
            joints = np.asarray(state.get(f"{side}_arm_joint_state", []), dtype=np.float32).reshape(-1)
            grip = np.asarray(state.get(f"{side}_ee_joint_state", [0.0]), dtype=np.float32).reshape(-1)
            if joints.shape != (count,) or not np.isfinite(joints).all():
                raise ValueError(f"{side}_arm_joint_state must have {count} finite values")
            if grip.shape != (1,) or not np.isfinite(grip).all() or not 0.0 <= float(grip[0]) <= 1.0:
                raise ValueError(f"{side}_ee_joint_state must be one value in [0, 1]")
            angles[arm, :count] = joints
            gripper[arm] = float(grip[0]) if count else 0.0
        images = [_image(vision.get(name), f"vision/{name}") for name in self.camera_names]
        instruction = obs.get("instruction") or "follow the instruction"
        if isinstance(instruction, (list, tuple)):
            instruction = instruction[0] if instruction else "follow the instruction"
        return {**context, "image": images, "lang": str(instruction), "state_angle": angles, "state_gripper": gripper}

    def _infer(self, obs: Mapping):
        example = self._example(obs)
        context = (torch.autocast("cuda", dtype=torch.bfloat16)
                   if self.device.type == "cuda" else contextlib.nullcontext())
        with torch.inference_mode(), context:
            result = self.model.predict_action([example])
        packed_value = result["packed_actions"][0]
        packed = (packed_value.detach().float().cpu().numpy() if torch.is_tensor(packed_value)
                  else np.asarray(packed_value, dtype=np.float32))
        if packed.ndim != 2 or not np.isfinite(packed).all():
            raise ValueError(f"Expected a finite action chunk, got {packed.shape}")
        packed = packed[:self.execute_horizon]
        mask = np.asarray(example["joint_valid_mask"], dtype=bool)
        dims = [int(row.sum()) for row in mask]
        expected = sum(dim + 1 for dim in dims if dim)
        if packed.shape[1] != expected:
            raise ValueError(f"Expected packed action width {expected}, got {packed.shape}")
        rows = []
        for row in packed:
            action, offset = {}, 0
            for side, dim in zip(_SIDES, dims):
                action[f"{side}_arm_joint_state"] = row[offset:offset + dim].astype(np.float32, copy=True) if dim else np.empty(0, np.float32)
                action[f"{side}_ee_joint_state"] = np.asarray([row[offset + dim] if dim else 0.0], dtype=np.float32)
                if dim:
                    offset += dim + 1
            rows.append(action)
        return rows
