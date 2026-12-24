"""Run a short offline training and inference cycle on generated arrays."""

import argparse
import csv
import shutil
import sys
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
            test_set=rng.integers(0, 256, (3, 64, 128), dtype="uint8"),
            masks=rng.integers(0, 5, (16, 64, 128), dtype="uint8"),
        )


def run(task, variant):
    directory = Path(__file__).resolve().parent / task
    sys.path.insert(0, str(directory))
    filename = "058" if task == "segmentation" and variant == "dilated" else task
    notebook = nbformat.read(directory / f"{filename}.ipynb", as_version=4)
    nbformat.validate(notebook)
    namespace = {"__name__": "__main__"}
    for index, cell in enumerate(notebook.cells):
        if cell.cell_type != "code":
            continue
        # Keep the full architecture but skip external weights and long runs.
        source = cell.source.replace('weights="imagenet"', 'weights=None')
        source = source.replace("64, 100", "4, 1").replace("epochs=100", "epochs=1")
        if task == "segmentation":
            source = source.replace("epochs = 300", "epochs = 1")
            source = source.replace("write_csv = False", "write_csv = True")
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
    if task == "classification":
        shutil.copy(directory / "model.py", "model.py")
        sys.path.insert(0, os.getcwd())
        from model import Model

        wrapper = Model()
        np.testing.assert_array_equal(wrapper.predict(namespace["X_test"][:2]), predicted[:2])
    else:
        expected = 2145829 if variant == "focal" else 2551637
        assert namespace["saved"].count_params() == expected
        with open(f"submission_{variant}.csv", newline="") as stream:
            rows = list(csv.reader(stream))
        assert rows[0] == ["id", *map(str, range(8192))]
        assert [row[0] for row in rows[1:]] == ["0", "1", "2"]
        assert all(len(row) == 8193 and set(row[1:]) <= set("01234") for row in rows[1:])
    print("PASS", filename, predicted.shape)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["classification", "segmentation"])
    parser.add_argument("--variant", choices=["focal", "dilated"], default="focal")
    args = parser.parse_args()
    os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "3")
    os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    with tempfile.TemporaryDirectory() as workdir:
        cwd = Path.cwd()
        try:
            os.chdir(workdir)
            write_inputs(args.task)
            run(args.task, args.variant)
        finally:
            os.chdir(cwd)
