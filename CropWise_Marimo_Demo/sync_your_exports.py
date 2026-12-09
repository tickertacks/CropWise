"""Synchronize the *complete* saved outputs of your final Jupyter notebook.

Usage: python sync_your_exports.py "C:/path/to/your/Jupyter/project"

Never retrains or tunes the model, and never mixes files from different runs.
The source directory must have the model, feature schema, and all metrics exports.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
import os
import sys

from cropwise_core import load_assets

DEST = Path(__file__).resolve().parent
FILES = [
    ("models/cropwise_xgboost_bundle.joblib", "models/cropwise_xgboost_bundle.joblib"),
    ("models/cropwise_model_metadata.json", "models/cropwise_model_metadata.json"),
    ("models/cropwise_feature_schema.json", "models/cropwise_feature_schema.json"),
    ("results/final_xgb_test_metrics.csv", "results/final_xgb_test_metrics.csv"),
    ("results/final_xgb_test_per_crop.csv", "results/final_xgb_test_per_crop.csv"),
    ("results/final_xgb_feature_importance.csv", "results/final_xgb_feature_importance.csv"),
    ("results/cropwise_demo_examples.csv", "data/cropwise_demo_examples.csv"),
]


def main():
    if len(sys.argv) != 2:
        sys.exit('Usage: python sync_your_exports.py "C:/path/to/CropWise"')

    source = Path(sys.argv[1]).expanduser().resolve()
    if not source.is_dir():
        sys.exit(f"Source folder not found: {source}")

    missing = [src for src, _ in FILES if not (source / src).is_file()]
    if missing:
        sys.exit("Sync cancelled: missing required exports:\n" +
                 "\n".join(f"  - {name}" for name in missing) +
                 "\nThe demo has NOT been changed. Run the exports in 05_ML_Final_Evaluation.ipynb.")

    # Validate the complete source artifact set in isolation *before* touching the demo.
    with TemporaryDirectory(prefix="cropwise_sync_") as temp_dir:
        staging = Path(temp_dir)
        for src, dst in FILES:
            dest_path = staging / dst
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source / src, dest_path)

        try:
            source_assets = load_assets(staging)
        except Exception as exc:
            sys.exit(f"Sync cancelled: exports disagree or are unreadable: {exc}\n"
                     "The demo has NOT been changed.")

        # Keep backups to restore the included model and outputs if copying fails.
        backups = staging / "backups"
        for _, dst in FILES:
            original = DEST / dst
            if original.is_file():
                backup = backups / dst
                backup.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(original, backup)

        changed = []
        try:
            for _, dst in FILES:
                destination = DEST / dst
                destination.parent.mkdir(parents=True, exist_ok=True)
                temporary_destination = destination.with_name(destination.name + ".copying")
                shutil.copy2(staging / dst, temporary_destination)
                os.replace(temporary_destination, destination)
                changed.append(dst)
            load_assets(DEST)  # Recheck the installed set.
        except Exception as exc:
            for dst in changed:
                backup = backups / dst
                original = DEST / dst
                if backup.is_file():
                    shutil.copy2(backup, original)
                elif original.exists():
                    original.unlink()
            sys.exit(f"Sync failed; previous demo assets restored: {exc}")

    print("Verified all seven exports from 05_ML_Final_Evaluation.ipynb:")
    for name in changed:
        print("  +", name)
    print(f"Matching final test top-3: {source_assets['metrics']['Top-3 accuracy']:.2%}")
    print("Next: python -m unittest discover -s tests -v")
    print("Then: marimo run app.py")


if __name__ == "__main__":
    main()
