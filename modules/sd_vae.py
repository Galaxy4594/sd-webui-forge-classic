import os
from typing import OrderedDict

import torch

from backend import memory_management, utils
from modules import hashes, paths, sd_models, shared

vae_path = os.path.abspath(os.path.join(paths.models_path, "VAE"))
vae_ignore_keys: set[str] = {"model_ema.decay", "model_ema.num_updates"}
vae_dict: OrderedDict[str, os.PathLike] = OrderedDict()

base_vae: dict[str, torch.Tensor] = None
loaded_vae_file: os.PathLike = None
checkpoint_info: "sd_models.CheckpointInfo" = None


@torch.inference_mode()
def _load_vae_dict(model, vae_sd: dict):
    sd = {k: v for k, v in vae_sd.items() if k[0:4] != "loss" and k not in vae_ignore_keys}
    model.first_stage_model.load_state_dict(sd)


def get_loaded_vae_name() -> str:
    if loaded_vae_file is None:
        return None
    return os.path.basename(loaded_vae_file)


def get_loaded_vae_hash() -> str:
    if loaded_vae_file is None:
        return None

    sha256 = hashes.sha256(loaded_vae_file, f"vae/{os.path.basename(loaded_vae_file)}")
    return sha256[0:10] if sha256 else None


def store_base_vae(model):
    global base_vae, checkpoint_info
    assert loaded_vae_file is None
    memory_management.logger.debug("Storing Original VAE...")
    base_vae = {k: v.detach().cpu().clone() for k, v in model.first_stage_model.state_dict().items()}
    checkpoint_info = model.sd_checkpoint_info


def delete_base_vae():
    global base_vae, checkpoint_info
    base_vae = None
    checkpoint_info = None
    memory_management.soft_empty_cache()


def restore_base_vae(model):
    global loaded_vae_file
    if base_vae is None:
        return
    memory_management.logger.debug("Restoring Original VAE...")
    _load_vae_dict(model, base_vae)
    loaded_vae_file = None
    delete_base_vae()


def get_filename(filepath: os.PathLike) -> str:
    return os.path.basename(filepath)


def refresh_vae_list():
    vae_dict.clear()

    file_extensions = ("ckpt", "pt", "pth", "bin", "safetensors", "sft", "gguf")
    vae_only_suffixes = tuple(f".vae.{ext}" for ext in file_extensions)
    all_suffixes = tuple(f".{ext}" for ext in file_extensions)

    candidates: set[str] = set()

    def _collect(base_dir: os.PathLike, suffixes: tuple[str, ...]):
        if not base_dir or not os.path.isdir(base_dir):
            return
        for root, dirs, files in os.walk(base_dir, followlinks=True):
            dirs[:] = [d for d in dirs if not d.startswith(".")]
            for filename in files:
                if filename.startswith("."):
                    continue
                if filename.lower().endswith(suffixes):
                    candidates.add(os.path.join(root, filename))

    _collect(sd_models.model_path, vae_only_suffixes)

    seen_vae_dirs: set[str] = set()
    for _dir in (vae_path, *shared.cmd_opts.vae_dirs):
        if not _dir:
            continue
        norm_dir = os.path.normcase(os.path.abspath(_dir))
        if norm_dir in seen_vae_dirs:
            continue
        seen_vae_dirs.add(norm_dir)
        _collect(_dir, all_suffixes)

    for filepath in sorted(candidates, key=lambda path: shared.natural_sort_key(get_filename(path))):
        name = get_filename(filepath)
        vae_dict[name] = filepath


def reload_vae_weights(vae: str) -> bool:
    if vae in (None, "None"):
        return False

    store_base_vae(shared.sd_model)
    vae_sd = utils.load_torch_file(vae)
    _load_vae_dict(shared.sd_model, vae_sd)
    return True


def restore_vae_weights():
    restore_base_vae(shared.sd_model)
