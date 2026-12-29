"""Score a trained RF-DETR-nano checkpoint on the test split.

Runs rfdetr's own test evaluation (the one ``run_test`` does at the end of
training) as a separate step, so a failure here never costs the trained
weights. Writes the metrics in the schema of YOLO's ``evaluate.py``; precision
and recall are at the best-F1 confidence, like ultralytics' mp/mr.

    uv run python scripts/test.py \
        --checkpoint data/02_models/rfdetr/best/checkpoint_best_total.pth \
        --test-dir data/test/yolo_test --short-side 576 \
        --output data/03_reporting/rfdetr/eval/eval_results.json
"""

import argparse
import json
import logging
import sys
import tempfile
from pathlib import Path

import torch
from rfdetr import RFDETRNano
from rfdetr.training import RFDETRDataModule, RFDETRModelModule, build_trainer

from rfdetr_nano_resolution import rfdetr_patches

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def _rfdetr_layout(test_dir: Path, root: Path) -> None:
    """Link pyro-dataset's yolo_test into the layout rfdetr's YOLO loader wants.

    It reads ``data.yaml`` and ``test/{images,labels}``, and recognizes a YOLO
    dataset by a ``train/images`` folder, left empty here. The single class is
    written here rather than read, as the training does.
    """
    (root / "train" / "images").mkdir(parents=True)
    (root / "test").mkdir()
    for d in ("images", "labels"):
        (root / "test" / d).symlink_to((test_dir / d / "test").resolve())
    (root / "data.yaml").write_text("nc: 1\nnames: [smoke]\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--test-dir", type=Path, required=True)
    p.add_argument("--short-side", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--num-workers", type=int, default=2)
    args = p.parse_args()

    # Same eval transforms as during training (see rfdetr_patches).
    rfdetr_patches.apply()
    with tempfile.TemporaryDirectory() as tmp:
        data, logs = Path(tmp) / "data", Path(tmp) / "logs"
        _rfdetr_layout(args.test_dir, data)
        model = RFDETRNano(resolution=args.short_side, num_classes=1)
        config = model.get_train_config(
            dataset_dir=str(data),
            output_dir=str(logs),
            resolution=args.short_side,
            square_resize_div_64=False,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            tensorboard=False,
            wandb=False,
            mlflow=False,
            # Otherwise rfdetr's EMA callback may swap other weights in for test.
            use_ema=False,
        )
        module = RFDETRModelModule(model.model_config, config)
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        module.model.load_state_dict(ckpt["model"], strict=True)
        trainer = build_trainer(config, model.model_config)
        [metrics] = trainer.test(
            module, datamodule=RFDETRDataModule(model.model_config, config)
        )

    keys = {
        "precision": "test/precision",
        "recall": "test/recall",
        "map50": "test/mAP_50",
        "map50_95": "test/mAP_50_95",
    }
    if missing := [k for k in keys.values() if k not in metrics]:
        sys.exit(f"Test metrics {missing} missing from rfdetr's output: {metrics}")
    results = {k: float(metrics[v]) for k, v in keys.items()}
    results |= {
        "model_dir": str(args.checkpoint.parent),
        "data": str(args.test_dir),
        "split": "test",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2))
    logger.info("Test metrics written to %s: %s", args.output, results)


if __name__ == "__main__":
    main()
