import json

from .factory import create_model_from_config
from .utils import load_ckpt_state_dict

from huggingface_hub import hf_hub_download

def get_pretrained_model(name: str, *, local_files_only: bool = False):
    # AbstractMusic change: `local_files_only` reads the Hugging Face cache only (the checkpoint
    # and the T5 text encoder its conditioning config names); a missing file raises
    # huggingface_hub's LocalEntryNotFoundError (a FileNotFoundError) or transformers' OSError.

    model_config_path = hf_hub_download(name, filename="model_config.json", repo_type='model', local_files_only=local_files_only)

    with open(model_config_path) as f:
        model_config = json.load(f)
    if local_files_only:
        for item in model_config.get("model", {}).get("conditioning", {}).get("configs", []):
            if item.get("type") in ("t5", "lut"):  # the conditioners that load from the Hub
                item.setdefault("config", {})["local_files_only"] = True

    # Try the model.safetensors file first; if it doesn't exist, the model.ckpt file. The
    # weights are found (or not) before the model and its text encoder are built.
    try:
        model_ckpt_path = hf_hub_download(name, filename="model.safetensors", repo_type='model', local_files_only=local_files_only)
    except Exception as e:
        if local_files_only:
            raise
        model_ckpt_path = hf_hub_download(name, filename="model.ckpt", repo_type='model')

    model = create_model_from_config(model_config)

    model.load_state_dict(load_ckpt_state_dict(model_ckpt_path))

    return model, model_config