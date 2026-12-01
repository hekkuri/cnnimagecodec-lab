"""Compare loss and training quantizer from identical baseline weights (default b=2)."""

import argparse
import csv
import math
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras

from improved_codec import build_models, image_paths, load_images
from test import codec_result, configure_coder, mean_ssim


VARIANTS = {
    "control": ("mse", "noise"),
    "ssim_only": ("combined", "noise"),
    "ste_only": ("mse", "ste"),
    "both": ("combined", "ste"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bits", type=int, default=2, choices=[1, 2, 3, 4])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("epochs must be positive")

    root = Path(__file__).parent
    train_images = load_images(image_paths(root / "train"))
    test_paths = image_paths(root / "test")[:20]
    test_images = load_images(test_paths)
    output = root / "results" / "ablation"
    streams = output / "bitstreams"
    streams.mkdir(parents=True, exist_ok=True)
    model_dir = root / "models" / "ablation"
    model_dir.mkdir(parents=True, exist_ok=True)
    configure_coder(args.bits)
    summary = []

    for name in args.variants:
        loss, quantization = VARIANTS[name]
        keras.backend.clear_session()
        tf.keras.utils.set_random_seed(42)
        source = tf.data.Dataset.from_tensor_slices(train_images)
        source = source.shuffle(len(train_images), seed=42, reshuffle_each_iteration=True).repeat()
        source = source.map(lambda image: (image, image), num_parallel_calls=tf.data.AUTOTUNE)
        source = source.batch(24).prefetch(tf.data.AUTOTUNE)
        autoencoder, encoder, decoder = build_models(args.bits, quantization, loss)
        encoder.set_weights(keras.models.load_model(
            root / "models" / f"encoder_1_{args.bits}.h5", compile=False).get_weights())
        decoder.set_weights(keras.models.load_model(
            root / "models" / f"decoder_1_{args.bits}.h5", compile=False).get_weights())
        print(f"Training {name}: loss={loss}, quantization={quantization}", flush=True)
        autoencoder.fit(source, steps_per_epoch=math.ceil(len(train_images) / 24),
                        epochs=args.epochs, verbose=2)
        encoder.save(model_dir / f"encoder_b{args.bits}_{name}.h5")
        decoder.save(model_dir / f"decoder_b{args.bits}_{name}.h5")

        rows = []
        for path, image in zip(test_paths, test_images):
            bpp, reconstructed = codec_result(
                image, encoder, decoder, args.bits,
                streams / f"b{args.bits}_{name}_{path.stem}.bin", True)
            rows.append({"image": path.name, "bpp": bpp,
                         "ssim": mean_ssim(image, reconstructed)})
        with (output / f"b{args.bits}_{name}.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=("image", "bpp", "ssim"), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        result = {"variant": name, "loss": loss, "quantization": quantization,
                  "bits": args.bits, "epochs": args.epochs,
                  "bpp": float(np.mean([row["bpp"] for row in rows])),
                  "ssim": float(np.mean([row["ssim"] for row in rows]))}
        summary.append(result)
        print(result, flush=True)

    with (output / f"b{args.bits}_summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=summary[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    main()
