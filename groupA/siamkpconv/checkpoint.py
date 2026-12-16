"""Load Siamese KPConv weights: Iris de Gelis's torch-points3d checkpoints, ours (train.py), or a plain state_dict.

Iris's .pt files need omegaconf installed (her run_config is an OmegaConf object) and weights_only=False.
The weights are never modified: they are loaded with strict=True, so any mismatch raises.
"""
import torch

from .siamese_kpconv import SiameseKPConv


def load_state_dict(path, weight_name="best_miou_ch"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(ck, dict) and "models" in ck:              # Iris / torch-points3d checkpoint
        sd = ck["models"].get(weight_name, ck["models"]["latest"])
    elif isinstance(ck, dict) and "state_dict" in ck:        # our train.py checkpoints
        sd = ck["state_dict"]
    else:
        sd = ck
    return {k.replace("module.", ""): v for k, v in sd.items()}


def load_model(path, device="cuda" if torch.cuda.is_available() else "cpu", weight_name="best_miou_ch",
               first_subsampling=1.0):
    """SiameseKPConv in eval mode with the checkpoint's weights (strict). Iris's run: first_subsampling 1 m."""
    sd = load_state_dict(path, weight_name)
    model = SiameseKPConv(num_classes=sd["FC_layer.Class.weight"].shape[0], first_subsampling=first_subsampling)
    model.load_state_dict(sd, strict=True)
    return model.to(device).eval()
