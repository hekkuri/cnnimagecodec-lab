"""Train one improved codec per quantization bit depth using train/ only."""

import argparse
import math
from pathlib import Path

import tensorflow as tf
from tensorflow import keras

from improved_codec import build_models, image_paths, load_images


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bits", type=int, nargs="+", default=[1, 2, 3, 4], choices=[1, 2, 3, 4])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs and batch-size must be positive")

    tf.keras.utils.set_random_seed(args.seed)
    print("GPU devices:", tf.config.list_physical_devices("GPU"))
    root = Path(__file__).parent
    model_dir = root / "models" / "improved"
    images = load_images(image_paths(root / "train"))
    if len(images) < 2:
        parser.error("at least two training images are required")
    model_dir.mkdir(parents=True, exist_ok=True)
    print(f"Training images: {len(images)}")

    for bits in args.bits:
        source = tf.data.Dataset.from_tensor_slices(images)
        source = source.shuffle(len(images), seed=args.seed, reshuffle_each_iteration=True).repeat()
        source = source.map(lambda image: (image, image), num_parallel_calls=tf.data.AUTOTUNE)
        source = source.batch(args.batch_size).prefetch(tf.data.AUTOTUNE)
        autoencoder, encoder, decoder = build_models(bits)
        encoder.set_weights(keras.models.load_model(root / "models" / f"encoder_1_{bits}.h5", compile=False).get_weights())
        decoder.set_weights(keras.models.load_model(root / "models" / f"decoder_1_{bits}.h5", compile=False).get_weights())
        print(f"Training b={bits}")
        autoencoder.fit(
            source,
            steps_per_epoch=math.ceil(len(images) / args.batch_size),
            epochs=args.epochs,
            verbose=2,
        )
        encoder.save(model_dir / f"encoder_{bits}.h5")
        decoder.save(model_dir / f"decoder_{bits}.h5")


if __name__ == "__main__":
    main()
