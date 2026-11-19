"""Resolve and load a policy checkpoint for serving."""
from __future__ import annotations

import gc
import hashlib
import json
from pathlib import Path

import sys

import torch
from omegaconf import OmegaConf

REPO = Path(__file__).resolve().parents[1]
CODE = REPO / "robomorpher"
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))
from utils.inference_paths import bind_checkpoint_assets, dataset_asset_id, select_checkpoint


def _canonical(value):
    return json.loads(json.dumps(value, sort_keys=True, default=str))


def _host_neutral(item):
    # Both layouts refer to the same released dataset. Numeric stats and
    # fingerprints elsewhere in the contract still undergo their usual checks.
    dataset = dataset_asset_id(item)
    if dataset:
        return dataset
    for marker in ("EmbodiBench/", "RoboTwin/"):
        index = item.find(marker)
        if index >= 0:
            return item[index:]
    return item


def _contract_for_compare(value):
    value = _canonical(value)

    def replace(item):
        if isinstance(item, str):
            item = _host_neutral(item)
            if item == "qwenpi_v3_action_mlp_with_sinusoidal":
                item = "qwenpi_v3_action_mlp_with_sinusoidal_time"
            return item
        if isinstance(item, list):
            return [replace(x) for x in item]
        if isinstance(item, dict):
            return {key: replace(child) for key, child in item.items()}
        return item

    return replace(value)


def _codec_spec_matches(saved, runtime):
    if _canonical(saved) == _canonical(runtime):
        return True
    if not isinstance(saved, dict) or not isinstance(runtime, dict):
        return False
    if saved.get("kind") != "continuous" or runtime.get("kind") != "continuous":
        return False
    left, right = dict(saved), dict(runtime)
    left.pop("fingerprint", None)
    right.pop("fingerprint", None)
    return _contract_for_compare(left) == _contract_for_compare(right)


def _df_stats_view(saved, runtime):
    left = _contract_for_compare(saved)
    right = _contract_for_compare(runtime)
    saved_forcing = ((left.get("discrete_diffusion") or {}).get("discrete_forcing")
                     if isinstance(left, dict) else None)
    runtime_diffusion = right.get("discrete_diffusion") if isinstance(right, dict) else None
    runtime_forcing = (runtime_diffusion.get("discrete_forcing")
                       if isinstance(runtime_diffusion, dict) else None)
    if (isinstance(saved_forcing, dict) and isinstance(runtime_forcing, dict)
            and "continuous_q01" not in saved_forcing):
        runtime_forcing.pop("continuous_q01", None)
        runtime_forcing.pop("continuous_q99", None)
    for contract in (left, right):
        if not isinstance(contract, dict):
            continue
        contract.pop("training_mode", None)
        contract.pop("angle_aux_loss", None)
        flow = contract.get("continuous_flow")
        if isinstance(flow, dict):
            flow.pop("continuous_flow_matching", None)
            norm = flow.get("normalization")
            if isinstance(norm, dict):
                if norm.get("mode") == "slot_q99_q01":
                    norm["mode"] = "q99"
                norm.pop("physical_bounds", None)
        diffusion = contract.get("discrete_diffusion")
        if isinstance(diffusion, dict):
            maskgit = diffusion.get("maskgit")
            if isinstance(maskgit, dict):
                for key in ("train_mask_schedule", "decode_schedule"):
                    if key in maskgit and maskgit[key] == diffusion.get(key):
                        del maskgit[key]
            diffusion.pop("no_mask_token_prob", None)
            diffusion.pop("use_simple_max", None)
            diffusion.pop("rtc", None)
            forcing = diffusion.get("discrete_forcing")
            if isinstance(forcing, dict):
                forcing.pop("continuous_inference_mode", None)
            if diffusion.get("representation") == "bin":
                diffusion.pop("representation")
    return left, right


def _model_contract_matches(saved, runtime):
    left, right = _df_stats_view(saved, runtime)
    if (isinstance(left, dict) and isinstance(right, dict)
            and left.get("framework") == right.get("framework") == "QwenPI_v3"):
        saved_flow, runtime_flow = left.get("continuous_flow"), right.get("continuous_flow")
        if (isinstance(saved_flow, dict) and isinstance(runtime_flow, dict)
                and "action_type" not in saved_flow and "ee_pose" not in saved_flow
                and runtime_flow.get("action_type") == "joint"
                and runtime_flow.get("ee_pose", "__missing__") is None):
            saved_flow["action_type"] = "joint"
            saved_flow["ee_pose"] = None
    if (isinstance(left, dict) and isinstance(right, dict)
            and left.get("action_representation") == "continuous"
            and right.get("action_representation") == "continuous"
            and isinstance(left.get("codec"), dict) and isinstance(right.get("codec"), dict)):
        left["codec"] = dict(left["codec"])
        right["codec"] = dict(right["codec"])
        left["codec"]["fingerprint"] = "__continuous_codec_verified__"
        right["codec"]["fingerprint"] = "__continuous_codec_verified__"
    return left == right


def _saved_df_stats(saved_contract):
    if not isinstance(saved_contract, dict):
        return None
    diffusion = saved_contract.get("discrete_diffusion")
    forcing = diffusion.get("discrete_forcing") if isinstance(diffusion, dict) else None
    if not isinstance(forcing, dict) or "continuous_q01" not in forcing:
        return None
    return forcing["continuous_q01"], forcing["continuous_q99"]


def _translate_saved_continuous_config(config):
    action = config.framework.action_model
    action.pop("continuous_flow_matching", None)
    action.pop("ee_bounds_mode", None)
    action.pop("rtc", None)
    forcing = action.get("discrete_forcing")
    if OmegaConf.is_config(forcing) or isinstance(forcing, dict):
        mode = str(forcing.pop("continuous_inference_mode", "")).lower()
        mirrored_steps = forcing.pop("num_continuous_steps", None)
        if "continuous_inference_steps" not in forcing and mirrored_steps is not None:
            forcing["continuous_inference_steps"] = mirrored_steps
        source_alpha = forcing.pop("continuous_source_alpha", None)
        if source_alpha is not None:
            forcing["alpha"] = source_alpha
        if mode == "one_step":
            forcing["continuous_inference_steps"] = 1
        for key in ("continuous_num_layers", "continuous_hidden_dim", "continuous_num_heads",
                    "detach_discrete_source", "branch_input_mode", "conditioning_layout",
                    "disjoint_branch_batch_routing", "isolate_branch_tokens_before_shared",
                    "allow_branch_communication", "branch_communication_on_self_attention"):
            forcing.pop(key, None)
    name = action.get("continuous_normalization")
    if name == "slot_q99_q01":
        action.continuous_normalization = "q99"
    elif name == "physical_bounds":
        action.continuous_normalization = "minmax"


def _install_pinned_state_quantiles(config, saved_contract):
    if not isinstance(saved_contract, dict):
        return
    encoding = saved_contract.get("state_encoding")
    tokenizer = encoding.get("tokenizer") if isinstance(encoding, dict) else None
    pinned = tokenizer.get("normalization") if isinstance(tokenizer, dict) else None
    if not isinstance(pinned, dict) or "q01" not in pinned:
        return
    state = config.framework.action_model.setdefault("state_tokenizer", {})
    for key in ("angle_low", "angle_high", "normalization", "value_low", "value_high"):
        state.pop(key, None)
    state["state_stats"] = pinned


def _install_pinned_df_stats(model, saved_contract):
    pinned = _saved_df_stats(saved_contract)
    if pinned is None or not hasattr(model, "_df_q01"):
        return
    q01, q99 = pinned
    model._df_q01 = torch.tensor(q01, dtype=torch.float32)
    model._df_q99 = torch.tensor(q99, dtype=torch.float32)
    forcing = getattr(model, "_diffusion_contract", {}).get("discrete_forcing")
    if isinstance(forcing, dict):
        forcing["continuous_q01"] = list(q01)
        forcing["continuous_q99"] = list(q99)
    live = getattr(model, "discrete_forcing_config", None)
    if isinstance(live, dict):
        live["continuous_q01"] = list(q01)
        live["continuous_q99"] = list(q99)


def resolve_checkpoint(value=None, *, bench=None, action_type="joint", seed=0) -> Path:
    return select_checkpoint(REPO, value, bench=bench, action_type=action_type, seed=seed)


def read_meta(path: Path):
    from utils.training.checkpointing import policy_meta_path
    meta_path = policy_meta_path(path)
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint metadata: {meta_path}")
    return torch.load(meta_path, map_location="cpu", weights_only=False)


def read_checkpoint(path: Path):
    from utils.training.checkpointing import load_weight_checkpoint
    return load_weight_checkpoint(path)


def load_inference_model(checkpoint: str, *, device=None):
    """Build the policy on CPU and load the weight file. Optimizer state is ignored."""
    from model.policy_factory import build_policy

    path = resolve_checkpoint(checkpoint)
    weights, payload = read_checkpoint(path)
    required = {"config", "codec_spec", "contract", "global_step"}
    if not required <= payload.keys():
        raise ValueError(f"Not a complete policy checkpoint: missing {sorted(required - payload.keys())}")
    config = OmegaConf.create(payload["config"])
    saved_backbone = config.framework.qwenvl.base_vlm
    bind_checkpoint_assets(REPO, config, path)
    if device is not None and torch.device(device).type == "cpu":
        if config.framework.qwenvl.get("attn_implementation") == "flash_attention_2":
            config.framework.qwenvl.attn_implementation = "sdpa"
    saved_contract = payload["contract"].get("model_contract", payload["contract"])
    _translate_saved_continuous_config(config)
    _install_pinned_state_quantiles(config, saved_contract)
    with torch.device("cpu"):
        model = build_policy(config)
    _install_pinned_df_stats(model, saved_contract)
    if not _codec_spec_matches(payload["codec_spec"], model.codec.spec.to_dict()):
        raise ValueError("Action tokenizer spec does not match the policy checkpoint")
    runtime_contract = model.checkpoint_contract()
    if runtime_contract.get("backbone_id") == config.framework.qwenvl.base_vlm:
        runtime_contract["backbone_id"] = saved_backbone
    if not _model_contract_matches(saved_contract, runtime_contract):
        raise ValueError("Policy contract does not match the checkpoint")
    for parent in (path.parent, path.parent.parent):
        manifest = parent / "checkpoint_manifest.json"
        if manifest.is_file():
            digest = hashlib.sha256(json.dumps(_canonical(payload["contract"]), sort_keys=True).encode()).hexdigest()
            if json.loads(manifest.read_text()).get("contract_sha256") != digest:
                raise ValueError(f"Checkpoint contract differs from {manifest}")
            break
    state = dict(weights)
    if any(name.startswith(("codec.", "state_tokenizer.", "action_tokenizer.")) for name in state):
        raise ValueError("Policy checkpoint unexpectedly includes tokenizer tensors")
    state.update({f"codec.{name}": tensor for name, tensor in model.codec.state_dict().items()})
    live = model.state_dict()
    for name, value in list(state.items()):
        current = live.get(name)
        if torch.is_tensor(value) and torch.is_tensor(current) and value.dtype != current.dtype:
            state[name] = value.to(dtype=current.dtype)
    result = model.load_state_dict(state, strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise ValueError(f"Incomplete inference state: missing={result.missing_keys} unexpected={result.unexpected_keys}")
    model.requires_grad_(False).eval()
    metadata = {
        "checkpoint": str(path),
        "global_step": int(payload["global_step"]),
    }
    del state, payload
    gc.collect()
    return model, config, metadata
