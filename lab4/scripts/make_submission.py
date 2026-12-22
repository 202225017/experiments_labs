import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from gru_model import GRUForecaster
from pooled_ridge import decode_mode, make_drivers
from tcn_model import DilatedTCN
from transformer_model import CausalConvTransformer


ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "work" / "models"


@torch.no_grad()
def predict_tcn(model, checkpoint, x, batch_size=256):
    drivers = make_drivers(x, decode_mode(x[..., 4]), int(checkpoint["driver_variant"])).astype(np.float32)
    drivers = (drivers - checkpoint["channel_mean"]) / checkpoint["channel_std"]
    data = torch.from_numpy(drivers.transpose(0, 2, 1).copy())
    model.eval()
    chunks = [model(data[i : i + batch_size]).cpu() for i in range(0, len(data), batch_size)]
    pred = torch.cat(chunks).numpy() * checkpoint["y_std"] + checkpoint["y_mean"]
    return pred.astype(np.float32)


@torch.no_grad()
def predict_gru(model, checkpoint, x, batch_size=256):
    drivers = make_drivers(x, decode_mode(x[..., 4]), int(checkpoint.get("driver_variant", 1))).astype(np.float32)
    drivers = (drivers - checkpoint["channel_mean"]) / checkpoint["channel_std"]
    data = torch.from_numpy(drivers.copy())
    model.eval()
    chunks = [model(data[i : i + batch_size]).cpu() for i in range(0, len(data), batch_size)]
    pred = torch.cat(chunks).numpy() * checkpoint["y_std"] + checkpoint["y_mean"]
    return pred.astype(np.float32)


def load_predict(name, x):
    checkpoint = torch.load(MODELS / f"{name}_best.pt", map_location="cpu", weights_only=False)
    checkpoint.setdefault("driver_variant", 2 if name == "tcn_driver2_c80" else 1)
    checkpoint.setdefault("block_convs", 1)
    checkpoint.setdefault("context_mode", "causal")
    if checkpoint["architecture"].endswith("tcn_one_conv_residual"):
        model = DilatedTCN(
            int(checkpoint["input_channels"]),
            channels=int(checkpoint["channels"]),
            block_convs=int(checkpoint["block_convs"]),
            context_mode=checkpoint["context_mode"],
            global_pool=bool(checkpoint.get("global_pool", False)),
            thermal_head=bool(checkpoint.get("thermal_head", False)),
            thermal_only=bool(checkpoint.get("thermal_only", False)),
            thermal_states=int(checkpoint.get("thermal_states", 1)),
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        return predict_tcn(model, checkpoint, x)
    if checkpoint["architecture"] in {"causal_one_layer_gru"}:
        model = GRUForecaster(
            int(checkpoint["input_channels"]),
            hidden_size=int(checkpoint["channels"]),
            bidirectional=bool(checkpoint.get("bidirectional", False)),
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        return predict_gru(model, checkpoint, x)
    if checkpoint["architecture"] == "causal_conv_transformer":
        model = CausalConvTransformer(
            input_channels=int(checkpoint["input_channels"]),
            hidden_size=int(checkpoint["hidden_size"]),
            layers=int(checkpoint["layers"]),
            heads=int(checkpoint["heads"]),
            ff_size=int(checkpoint["ff_size"]),
            dropout=float(checkpoint["dropout"]),
            conv_stem=bool(checkpoint["conv_stem"]),
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        return predict_gru(model, checkpoint, x)
    raise ValueError(checkpoint["architecture"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="submission_current_best.csv")
    parser.add_argument("--threads", type=int, default=16)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    # Weights were non-negatively optimized on the single strict 2200-sample
    # holdout split shared by all component models.
    specs = [
        ("tcn_c128_full_v2", 0.061993),
        ("tcn_c128_seed2_full", 0.008584),
        ("tcn_centered_c128_full", 0.005931),
        ("tcn_centered_c128_seed2_full", 0.119886),
        ("tcn_global_c128_full", 0.005592),
        ("tcn_multithermal_full", 0.105277),
        ("tcn_multithermal_causal_full", 0.169604),
        ("tcn_multithermal8_causal_full", 0.133976),
        ("tcn_global_multithermal8_causal_full", 0.196530),
        ("tcn_multithermal_driver2_causal_full", 0.192625),
    ]
    total_weight = sum(w for _, w in specs)
    specs = [(name, w / total_weight) for name, w in specs]

    x = np.load(ROOT / "test_x.npy")
    ensemble = np.zeros((len(x), 96), dtype=np.float64)
    component_mae = {
        "tcn_c128_full_v2": 0.6451972126960754,
        "tcn_c128_seed2_full": 0.649648904800415,
        "tcn_centered_c128_full": 0.652168869972229,
        "tcn_centered_c128_seed2_full": 0.6486952304840088,
        "tcn_global_c128_full": 0.6511425971984863,
        "tcn_multithermal_full": 0.6338486671447754,
        "tcn_multithermal_causal_full": 0.6288936138153076,
        "tcn_multithermal8_causal_full": 0.6295949220657349,
        "tcn_global_multithermal8_causal_full": 0.6287188529968262,
        "tcn_multithermal_driver2_causal_full": 0.6307271718978882,
    }
    for name, weight in specs:
        pred = load_predict(name, x)
        print(
            json.dumps(
                {
                    "model": name,
                    "weight": weight,
                    "val_mae": component_mae[name],
                    "pred_min": float(pred.min()),
                    "pred_max": float(pred.max()),
                }
            ),
            flush=True,
        )
        ensemble += weight * pred

    if not np.isfinite(ensemble).all():
        raise RuntimeError("Non-finite test prediction")
    template = pd.read_csv(ROOT / "sample_submission.csv")
    if template.shape != (3389, 97):
        raise RuntimeError(f"Unexpected template shape: {template.shape}")
    prediction_columns = list(template.columns[1:])
    template[prediction_columns] = ensemble
    out_path = ROOT / args.output
    template.to_csv(out_path, index=False, encoding="utf-8", float_format="%.8f")
    np.save(ROOT / "work" / "test_ensemble_current_best.npy", ensemble.astype(np.float32))
    summary = {
        "file": str(out_path),
        "metric": "weighted ensemble",
        "validation_mae": 0.6194572,
        "models": [{"name": n, "weight": w} for n, w in specs],
        "shape": list(ensemble.shape),
        "min": float(ensemble.min()),
        "max": float(ensemble.max()),
        "mean": float(ensemble.mean()),
    }
    (ROOT / "work" / "current_best_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
