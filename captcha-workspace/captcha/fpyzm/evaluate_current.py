"""Evaluate the bundled Keras 2.2.4 weights with the installed Keras 3.

Run: python evaluate_current.py
Only inference is adapted; the original training code and weights are untouched.
Legacy GRU defaults: https://github.com/keras-team/keras/blob/2.2.4/keras/layers/recurrent.py
"""

import argparse
import json
import os
from pathlib import Path
import time

os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "4")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")

import h5py
import keras
import numpy as np
import tensorflow as tf

BASE = Path(__file__).resolve().parent


@keras.saving.register_keras_serializable(package="fpyzm")
def legacy_hard_sigmoid(x):
    # Keras 2.2.4 used this slope; Keras 3 hard_sigmoid uses a different one.
    return tf.clip_by_value(0.2 * x + 0.5, 0.0, 1.0)


def build_model():
    """Mirror model/ctc_model.py, explicitly preserving the old GRU defaults."""
    layers = keras.layers
    inputs = keras.Input(shape=(35, 90, 3))
    x = inputs
    number = 0
    for filters in (32, 64, 128):
        for _ in range(2):
            number += 1
            x = layers.Conv2D(
                filters, 3, activation="relu", padding="same",
                kernel_initializer="he_normal", name=f"conv2d_{number}",
            )(x)
        x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Permute((2, 1, 3), name="permute")(x)
    x = layers.TimeDistributed(layers.Flatten(), name="timedistrib")(x)
    x = layers.Dense(32, name="dense_1")(x)
    for number, merge_mode in enumerate(("sum", "concat"), start=1):
        x = layers.Bidirectional(
            layers.GRU(
                64, return_sequences=True, activation="tanh",
                recurrent_activation=legacy_hard_sigmoid,
                reset_after=False, implementation=1,
                kernel_initializer="he_normal", name=f"gru_{number}",
            ),
            merge_mode=merge_mode, name=f"bidirectional_{number}",
        )(x)
    x = layers.Dropout(0.25)(x)
    outputs = [
        layers.Dense(1288, activation="softmax", name="str_output")(x),
        layers.Dense(5, activation="softmax", name="color_output")(x),
    ]
    model = keras.Model(inputs, outputs)
    weights_path = BASE / "model/fpyzm_ctc_weights.h5"
    model.load_weights(weights_path)
    # Verify that every stored tensor was loaded exactly, including both GRUs.
    checked = 0
    with h5py.File(weights_path, "r") as archive:
        for layer in model.layers:
            if not layer.weights:
                continue
            group = archive[layer.name]
            saved = [group[name][()] for name in group.attrs["weight_names"]]
            actual = layer.get_weights()
            if len(saved) != len(actual):
                raise ValueError(f"Weight count mismatch: {layer.name}")
            for expected, loaded in zip(saved, actual):
                np.testing.assert_array_equal(loaded, expected)
                checked += 1
    print(f"Loaded and verified {checked} weight tensors", flush=True)
    return model


def decode(probabilities):
    """The original greedy CTC decoding, including its epsilon before log."""
    logits = tf.math.log(tf.transpose(probabilities, (1, 0, 2)) + 1e-7)
    lengths = tf.fill([tf.shape(probabilities)[0]], tf.shape(probabilities)[1])
    sparse, _ = tf.nn.ctc_greedy_decoder(logits, lengths)
    dense = tf.sparse.to_dense(sparse[0], default_value=-1).numpy()
    return [[int(item) for item in row if item >= 0] for row in dense]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, help="Evaluate only the first N samples")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.batch_size <= 0 or (args.limit is not None and args.limit <= 0):
        parser.error("Batch size and limit must be positive")
    inputs = np.load(BASE / "datasets/test/inputs.npy", mmap_mode="r")
    labels = [
        np.load(BASE / f"datasets/test/labels_{kind}.npy").astype(np.int64)
        for kind in ("str", "color")
    ]
    tables = [(BASE / name).read_text(encoding="utf-8") for name in ("string.txt", "color.txt")]
    count = min(len(inputs), args.limit) if args.limit else len(inputs)
    assert inputs.shape[1:] == (35, 90, 3)
    assert all(len(y) == len(inputs) and y.shape[1] == 6 for y in labels)
    assert [len(table) for table in tables] == [1287, 4]
    model = build_model()

    @tf.function(input_signature=[tf.TensorSpec((None, 35, 90, 3), tf.float32)])
    def infer(batch):
        return model(batch, training=False)

    records = []
    started = time.perf_counter()
    for start in range(0, count, args.batch_size):
        end = min(start + args.batch_size, count)
        batch = np.asarray(inputs[start:end], dtype=np.float32)
        if not np.isfinite(batch).all() or batch.min() < -1.001 or batch.max() > 1.001:
            raise ValueError("Expected finite image values already normalized to [-1, 1]")
        predictions = [decode(output) for output in infer(batch)]
        for offset, index in enumerate(range(start, end)):
            record = {"index": index}
            for kind, predicted, truth, table in zip(
                ("characters", "colors"), predictions, labels, tables
            ):
                ids = predicted[offset]
                target = truth[index].tolist()
                record[kind] = {
                    "predicted": "".join(table[item] for item in ids),
                    "expected": "".join(table[item] for item in target),
                    "exact_match": ids == target,
                }
            records.append(record)
        print(f"Evaluated {end}/{count}", flush=True)

    metrics = {"samples": count, "seconds": round(time.perf_counter() - started, 3)}
    for kind in ("characters", "colors"):
        correct = sum(row[kind]["exact_match"] for row in records)
        metrics[kind] = {"correct": correct, "accuracy": correct / count}
    both = sum(all(row[kind]["exact_match"] for kind in ("characters", "colors")) for row in records)
    metrics["both"] = {"correct": both, "accuracy": both / count}
    output = BASE / "test_results_current.json"
    output.write_text(json.dumps({
        "versions": {"keras": keras.__version__, "tensorflow": tf.__version__},
        "weights": "model/fpyzm_ctc_weights.h5",
        "metric": "Entire decoded sequence must match all 6 labels; no truncation",
        "metrics": metrics, "predictions": records,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    for row in records[:5]:
        print(json.dumps(row, ensure_ascii=False))
    print(f"Results: {output}")


if __name__ == "__main__":
    main()
