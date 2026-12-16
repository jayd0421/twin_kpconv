"""Siamese KPConv (de Gelis, Lefevre, Corpetti, ISPRS P&RS 2023) in plain PyTorch - hackathon group A.

    from siamkpconv import load_model
    model = load_model("SiameseKPConv.pt", "cuda")   # Iris's original weights, strict load
    logp = model(batch)   # Pointcept dict: coord/offset = date 2, coord_t1/offset_t1 = date 1 -> [N, 7] log-probs
"""
from .siamese_kpconv import SiameseKPConv, URB3DCD_CLASSES, CONFIG, count_parameters
from .checkpoint import load_model, load_state_dict

__all__ = ["SiameseKPConv", "URB3DCD_CLASSES", "CONFIG", "count_parameters", "load_model", "load_state_dict"]
