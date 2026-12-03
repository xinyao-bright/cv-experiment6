"""Independently check exported Fashion-MNIST results without importing torch.

Run after training: ``python verify_results.py``. The verifier recomputes test
metrics from exported probabilities and checks the three stratified subsets,
epoch histories, and validation selection. It does not rerun model inference.
When the official compressed label files are available under --data, their MD5
checksums and selected labels are also authenticated. Otherwise, the report
explicitly limits label checks to agreement among the exported files.
"""

import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import struct
import tempfile

import numpy as np


MODELS = ("finetune", "frozen_pretrained", "frozen_random")
INPUT_FILES = ("summary.json", "histories.csv", "predictions.csv",
               "split_indices.npz", "analysis.npz", "status.json")
EXACT_TOLERANCE = 1e-12
LOSS_TOLERANCE = 1e-6  # Saved CE uses float32 logits; CSV softmax uses float64.
SPLITS = {"train": (600, 60, 60000), "validation": (200, 20, 60000),
          "test": (1000, 100, 10000)}
LABEL_RESOURCES = {
    "train": ("train-labels-idx1-ubyte.gz", "25c81989df183df01b3e8a0aad5dffbe", 60000),
    "test": ("t10k-labels-idx1-ubyte.gz", "bb300cfdad3c16e7a12a480ee83cd310", 10000),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected, name, tolerance=EXACT_TOLERANCE):
    actual, expected = float(actual), float(expected)
    require(math.isfinite(actual) and math.isfinite(expected), f"{name} must be finite")
    require(abs(actual - expected) <= tolerance,
            f"{name}: recomputed {actual:.17g}, saved {expected:.17g}, "
            f"tolerance {tolerance:g}")


def array_close(actual, expected, name, tolerance=EXACT_TOLERANCE):
    actual, expected = np.asarray(actual), np.asarray(expected)
    require(actual.shape == expected.shape, f"{name} shapes differ")
    require(np.all(np.isfinite(actual)) and np.all(np.isfinite(expected)),
            f"{name} contains a non-finite value")
    require(np.all(np.abs(actual - expected) <= tolerance), f"{name} values differ")


def integer_array(values, name, count, upper):
    values = np.asarray(values)
    require(values.shape == (count,) and values.dtype.kind in "iu",
            f"{name} must contain {count} integer values")
    require(np.all((values >= 0) & (values < upper)), f"{name} contains an invalid value")
    return values


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path, columns):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames is not None, f"{path.name} is missing its header")
        require(len(reader.fieldnames) == len(set(reader.fieldnames)),
                f"{path.name} has duplicate column names")
        require(set(columns).issubset(reader.fieldnames),
                f"{path.name} is missing required columns")
        rows = list(reader)
    require(all(None not in row and all(value is not None for value in row.values())
                for row in rows), f"{path.name} has incomplete or extra CSV fields")
    return rows


def load_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def check_split(arrays, summary):
    declared = summary["data_split"]
    report = {}
    for name, (count, per_class, upper) in SPLITS.items():
        require(declared[name] == count, f"data_split.{name} must be {count}")
        indices = integer_array(arrays[name], f"{name} indices", count, upper)
        require(indices.dtype == np.dtype("int64"), f"{name} indices must use int64 for the recorded hash")
        require(len(np.unique(indices)) == count, f"{name} contains duplicate indices")
        labels = integer_array(arrays[f"{name}_labels"], f"{name} labels", count, 10)
        counts = np.bincount(labels, minlength=10)
        require(np.array_equal(counts, np.full(10, per_class)),
                f"{name} must contain {per_class} examples per class")
        if f"{name}_per_class" in declared:
            value = np.asarray(declared[f"{name}_per_class"])
            require(value.shape in ((), (10,)), f"{name}_per_class has an invalid shape")
            require(np.all(value == per_class), f"Declared {name} class counts differ")
        report[name] = {"total": count, "per_class": counts.tolist()}
    require(np.intersect1d(arrays["train"], arrays["validation"]).size == 0,
            "Training and validation overlap within the official training partition")
    report["unused_official_training_examples"] = 60000 - 600 - 200
    report["partition_note"] = "train/validation use official train; test uses official test"
    fingerprint = hashlib.sha256(b"".join(arrays[name].tobytes() for name in SPLITS)).hexdigest()
    require(fingerprint == declared["sha256"], "Split SHA-256 differs from summary")
    require(fingerprint == summary["config"]["split_sha256"], "Split SHA-256 differs from config")
    report["sha256"] = fingerprint
    return report


def check_official_labels(data, arrays):
    raw = data / "FashionMNIST" / "raw"
    available = all((raw / details[0]).is_file() for details in LABEL_RESOURCES.values())
    if not available:
        return {"status": "not_available",
                "scope": "exported labels agree; original labels were not authenticated"}
    labels, hashes = {}, {}
    for name, (filename, expected_md5, count) in LABEL_RESOURCES.items():
        compressed = (raw / filename).read_bytes()
        digest = hashlib.md5(compressed, usedforsecurity=False).hexdigest()
        require(digest == expected_md5, f"Official label resource {filename} has a wrong MD5")
        decoded = gzip.decompress(compressed)
        require(len(decoded) == 8 + count, f"{filename} has an invalid IDX length")
        magic, actual_count = struct.unpack(">II", decoded[:8])
        require(magic == 2049 and actual_count == count,
                f"{filename} has an invalid IDX label header")
        labels[name] = np.frombuffer(decoded, dtype=np.uint8, offset=8)
        plain = raw / filename.removesuffix(".gz")
        if plain.is_file():
            require(plain.read_bytes() == decoded, f"{plain.name} differs from its authenticated archive")
        hashes[filename] = {"md5": digest, "sha256": hashlib.sha256(compressed).hexdigest()}
    for name in SPLITS:
        source = labels["test" if name == "test" else "train"]
        require(np.array_equal(source[arrays[name]], arrays[f"{name}_labels"]),
                f"Exported {name} labels differ from the official dataset")
    return {"status": "PASS", "scope": "selected labels match official MD5-checked label archives",
            "label_resources": hashes}


def check_histories(results, summary):
    epochs = summary["config"]["epochs"]
    require(isinstance(epochs, int) and not isinstance(epochs, bool) and epochs > 0,
            "config.epochs must be a positive integer")
    rows = read_csv(results / "histories.csv",
                    ("model", "epoch", "train_loss", "train_accuracy",
                     "val_loss", "val_accuracy", "seconds"))
    require(len(rows) == len(MODELS) * epochs, "Unexpected history row count")
    grouped = {name: {} for name in MODELS}
    for row in rows:
        name = row["model"]
        require(name in MODELS, f"Unknown model in histories: {name}")
        epoch = int(row["epoch"])
        require(epoch not in grouped[name], f"Duplicate {name} epoch {epoch}")
        record = {}
        for key in ("train_loss", "train_accuracy", "val_loss", "val_accuracy", "seconds"):
            value = float(row[key])
            require(math.isfinite(value) and value >= 0,
                    f"Invalid {name} epoch {epoch} {key}")
            require("accuracy" not in key or value <= 1,
                    f"{name} epoch {epoch} {key} exceeds one")
            record[key] = value
        grouped[name][epoch] = record
    report = {}
    for name in MODELS:
        history = grouped[name]
        require(set(history) == set(range(1, epochs + 1)), f"{name} epochs are incomplete")
        selected = min(range(1, epochs + 1), key=lambda epoch: history[epoch]["val_loss"])
        saved = summary["models"][name]
        require(saved["best_epoch"] == selected,
                f"{name} best_epoch does not minimize validation CE (earliest tie)")
        close(history[selected]["val_loss"], saved["validation_loss"], f"{name} selected validation loss")
        report[name] = {"epochs": epochs, "best_epoch": selected,
                        "validation_loss": history[selected]["val_loss"]}
    return report


def recompute_metrics(probabilities, labels, name):
    p = np.asarray(probabilities)
    require(p.shape == (1000, 10) and p.dtype.kind == "f",
            f"{name} probabilities must be a 1000 by 10 floating-point array")
    require(np.all(np.isfinite(p)) and np.all((p >= 0) & (p <= 1)),
            f"{name} probabilities must be finite and between zero and one")
    array_close(p.sum(axis=1), np.ones(1000), f"{name} probability row sums")
    prediction = p.argmax(axis=1)
    confidence = p.max(axis=1)
    correct = int(np.count_nonzero(prediction == labels))
    confusion = np.bincount(10 * labels.astype(np.int64) + prediction,
                            minlength=100).reshape(10, 10)
    tp = np.diag(confusion).astype(np.float64)
    support, predicted_count = confusion.sum(axis=1), confusion.sum(axis=0)
    precision = np.divide(tp, predicted_count, out=np.zeros(10), where=predicted_count != 0)
    recall = np.divide(tp, support, out=np.zeros(10), where=support != 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(10), where=(precision + recall) != 0)
    true_probability = p[np.arange(1000), labels]
    require(np.all(true_probability > 0), f"{name} true-class probability is zero; CE cannot be verified")
    loss = float(-np.log(true_probability).mean())
    return {"total": 1000, "correct": correct, "errors": 1000 - correct,
            "accuracy": correct / 1000, "loss": loss, "macro_f1": float(f1.mean()),
            "confusion_matrix": confusion, "precision": precision, "recall": recall,
            "f1": f1, "support": support, "prediction": prediction, "confidence": confidence}


def check_predictions(results, summary, splits, analysis):
    columns = ["test_index", "true"]
    for name in MODELS:
        columns += [f"{name}_pred", f"{name}_confidence"]
        columns += [f"{name}_p{digit}" for digit in range(10)]
    rows = read_csv(results / "predictions.csv", columns)
    require(len(rows) == 1000, "predictions.csv must contain exactly 1000 test rows")
    indices = np.asarray([int(row["test_index"]) for row in rows], dtype=np.int64)
    labels = np.asarray([int(row["true"]) for row in rows], dtype=np.int64)
    integer_array(indices, "CSV official test indices", 1000, 10000)
    integer_array(labels, "CSV true labels", 1000, 10)
    require(np.array_equal(indices, splits["test"]), "CSV test order or indices differ from split_indices.npz")
    require(np.array_equal(labels, splits["test_labels"]), "CSV labels differ from split labels")
    integer_array(analysis["test_labels"], "analysis test labels", 1000, 10)
    require(np.array_equal(indices, analysis["test_indices"]), "analysis.npz official indices differ from CSV")
    require(np.array_equal(labels, analysis["test_labels"]), "analysis.npz labels differ from CSV")
    images = analysis["test_images"]
    require(images.shape == (1000, 28, 28) and images.dtype == np.uint8,
            "analysis.npz test_images must be uint8 with shape (1000,28,28)")
    report = {}
    for name in MODELS:
        p = np.asarray([[float(row[f"{name}_p{digit}"]) for digit in range(10)]
                        for row in rows], dtype=np.float64)
        array_close(p, analysis[f"{name}_probabilities"], f"{name} CSV/analysis probabilities")
        measured = recompute_metrics(p, labels, name)
        exported_prediction = np.asarray([int(row[f"{name}_pred"]) for row in rows])
        exported_confidence = np.asarray([float(row[f"{name}_confidence"]) for row in rows])
        require(np.array_equal(exported_prediction, measured["prediction"]),
                f"{name} CSV prediction is not the argmax probability")
        array_close(exported_confidence, measured["confidence"], f"{name} CSV confidence")
        saved = summary["models"][name]["clean"]
        for key in ("total", "correct"):
            require(saved[key] == measured[key], f"{name} clean {key} differs")
        if "errors" in saved:
            require(saved["errors"] == measured["errors"], f"{name} clean errors differ")
        close(measured["accuracy"], saved["accuracy"], f"{name} clean accuracy")
        close(measured["macro_f1"], saved["macro_f1"], f"{name} clean macro-F1")
        close(measured["loss"], saved["loss"], f"{name} clean CE", LOSS_TOLERANCE)
        saved_confusion = np.asarray(saved["confusion_matrix"])
        require(saved_confusion.shape == (10, 10) and saved_confusion.dtype.kind in "iu"
                and np.array_equal(saved_confusion, measured["confusion_matrix"]),
                f"{name} clean confusion matrix differs")
        per_class = saved["per_class"]
        require(len(per_class) == 10 and [item["label"] for item in per_class] == list(range(10)),
                f"{name} per-class labels must be 0 through 9")
        for digit, item in enumerate(per_class):
            require(item["support"] == int(measured["support"][digit]),
                    f"{name} class {digit} support differs")
            for key in ("precision", "recall", "f1"):
                close(measured[key][digit], item[key], f"{name} class {digit} {key}")
        wrong = np.flatnonzero(measured["prediction"] != labels)
        selected = wrong[np.argsort(-measured["confidence"][wrong], kind="stable")][:20]
        top_errors = summary["models"][name]["top_errors"]
        require(len(top_errors) == len(selected), f"{name} top_errors count differs")
        for position, item in zip(selected, top_errors):
            require(item["index"] == int(position) and item["test_index"] == int(indices[position]),
                    f"{name} top_errors order or index differs")
            require(item["true"] == int(labels[position]) and
                    item["pred"] == int(measured["prediction"][position]),
                    f"{name} top_errors labels differ")
            close(measured["confidence"][position], item["confidence"], f"{name} top_errors confidence")
        report[name] = {key: measured[key] for key in
                        ("total", "correct", "errors", "accuracy", "loss", "macro_f1")}
    return report


def verify(results, data):
    require(all((results / name).is_file() for name in INPUT_FILES),
            "Result files are incomplete; wait until training and all exports finish")
    hashes = {name: sha256(results / name) for name in INPUT_FILES}
    summary = json.loads((results / "summary.json").read_text(encoding="utf-8"))
    require(set(summary["models"]) == set(MODELS), "Summary must contain exactly the three planned models")
    status = json.loads((results / "status.json").read_text(encoding="utf-8"))
    require(status["status"] == "complete" and status["config"] == summary["config"],
            "Run is incomplete or status.json belongs to another configuration")
    for name in MODELS:
        saved = summary["models"][name]
        require(saved["parameter_count"] == 21806058, f"{name} total parameter count differs")
        expected_trainable = 21806058 if name == "finetune" else 20490
        require(saved["trainable_parameter_count"] == expected_trainable,
                f"{name} trainable parameter count differs")
        config_key = "finetune_learning_rate" if name == "finetune" else "probe_learning_rate"
        close(saved["learning_rate"], summary["config"][config_key], f"{name} learning rate")
        close(saved["dropout"], summary["config"]["dropout"], f"{name} dropout")
    splits = load_npz(results / "split_indices.npz")
    analysis = load_npz(results / "analysis.npz")
    report = {"schema_version": 1, "status": "PASS",
              "absolute_tolerance": {"metrics_and_probabilities": EXACT_TOLERANCE,
                                      "float32_cross_entropy": LOSS_TOLERANCE},
              "scope": "export consistency; does not rerun model inference",
              "input_sha256": hashes,
              "split": check_split(splits, summary),
              "official_label_authentication": check_official_labels(data, splits),
              "histories": check_histories(results, summary),
              "predictions": check_predictions(results, summary, splits, analysis)}
    require(hashes == {name: sha256(results / name) for name in INPUT_FILES},
            "An input changed during verification; wait until exports finish and retry")
    return report


def write_report(path, report):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix=".verification-", suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        except Exception:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    project = Path(__file__).resolve().parent
    parser.add_argument("--results", type=Path, default=project / "results")
    parser.add_argument("--data", type=Path, default=project / "data")
    args = parser.parse_args()
    try:
        report = verify(args.results, args.data)
    except (AssertionError, ValueError, KeyError, TypeError, OSError, csv.Error) as error:
        if args.results.is_dir():
            write_report(args.results / "verification.json",
                         {"schema_version": 1, "status": "FAIL",
                          "error_type": type(error).__name__,
                          "message": "Export verification failed; see the command error for details."})
        raise ValueError(f"Verification failed: {error}") from error
    write_report(args.results / "verification.json", report)
    print("PASS: stratified splits, selected epochs, 1000 probability rows, CE, "
          "confusion matrices and macro-F1 agree. Saved verification.json.")


if __name__ == "__main__":
    main()
