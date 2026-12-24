"""Run a short offline training and inference cycle on generated arrays."""

import argparse
import os
from pathlib import Path
import tempfile

import nbformat
import numpy as np


def write_inputs(task):
    rng = np.random.default_rng(42)
    if task == "classification":
        np.savez(
            "training_set_trimmed.npz",
            images=rng.integers(0, 256, (80, 96, 96, 3), dtype="uint8"),
            labels=np.arange(80).reshape(-1, 1) % 8,
        )
    else:
        np.savez(
            "mars.npz",
            images=rng.integers(0, 256, (16, 64, 128), dtype="uint8"),
            masks=rng.integers(0, 5, (16, 64, 128), dtype="uint8"),
        )


def run(task):
    directory = Path(__file__).resolve().parent / task
    notebook = nbformat.read(directory / f"{task}.ipynb", as_version=4)
    nbformat.validate(notebook)
    namespace = {"__name__": "__main__"}
    for index, cell in enumerate(notebook.cells):
        if cell.cell_type != "code":
            continue
        # Keep the full architecture but skip external weights and long runs.
        source = cell.source.replace('weights="imagenet"', 'weights=None')
        source = source.replace("64, 100", "4, 1").replace("epochs=100", "epochs=1")
        print(f"Running cell {index}", flush=True)
        exec(compile(source, f"{task} cell {index}", "exec"), namespace)

    if task == "classification":
        assert namespace["backbone"].trainable_weights
    predicted = namespace["pred"]
    assert predicted.shape == namespace["y_test"].shape
    assert np.isin(predicted, range(8 if task == "classification" else 5)).all()
    scores = namespace["saved"](namespace["X_test" if task == "classification" else "x_test"][:1], training=False).numpy()
    assert np.isfinite(scores).all()
    np.testing.assert_allclose(scores.sum(axis=-1), 1.0, atol=1e-5)
    print("PASS", task, predicted.shape)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["classification", "segmentation"])
    args = parser.parse_args()
    os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "3")
    os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    with tempfile.TemporaryDirectory() as workdir:
        cwd = Path.cwd()
        try:
            os.chdir(workdir)
            write_inputs(args.task)
            run(args.task)
        finally:
            os.chdir(cwd)
