"""Shared model and quantization for the improved 128x128 image codec."""

from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow import keras
from tensorflow.keras import layers

IMAGE_SIZE = 128
LATENT_SIZE = 16
LATENT_CHANNELS = 16


def image_paths(folder):
    paths = sorted(Path(folder).glob("*.png"),
                   key=lambda p: (0, int(p.stem)) if p.stem.isdigit() else (1, p.stem))
    if not paths:
        raise ValueError(f"No PNG images in {folder}")
    return paths


def load_images(paths):
    images = []
    for path in paths:
        with Image.open(path) as image:
            if image.size != (IMAGE_SIZE, IMAGE_SIZE):
                raise ValueError(f"Expected 128x128 image: {path}")
            images.append(np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0)
    return np.stack(images)


def quantize_numpy(latent, bits):
    latent = np.asarray(latent, dtype=np.float32)
    scale = np.maximum(np.max(latent, axis=(1, 2, 3), keepdims=True), 1e-8)
    levels = 1 << bits
    symbols = np.floor(np.clip(latent / scale, 0.0, 1.0 - 1e-7) * levels).astype(np.uint8)
    return symbols, scale


class HardQuantizer(layers.Layer):
    def __init__(self, bits, **kwargs):
        super().__init__(**kwargs)
        self.bits = bits

    def call(self, latent):
        scale = tf.maximum(tf.reduce_max(latent, axis=(1, 2, 3), keepdims=True), 1e-8)
        levels = float(1 << self.bits)
        symbols = tf.floor(tf.clip_by_value(latent / scale, 0.0, 1.0 - 1e-7) * levels)
        rounded = (symbols + 0.5) * scale / levels
        return latent + tf.stop_gradient(rounded - latent)


class NoiseQuantizer(layers.Layer):
    def __init__(self, bits, **kwargs):
        super().__init__(**kwargs)
        self.bits = bits

    def call(self, latent):
        scale = tf.reduce_max(latent)
        radius = 1.0 / (1 << (self.bits + 1))
        noise = tf.random.uniform(tf.shape(latent), -radius, radius)
        return latent + scale * noise


def reconstruction_loss(original, reconstructed):
    mse = tf.reduce_mean(tf.square(original - reconstructed))
    quality_loss = 1.0 - tf.reduce_mean(tf.image.ssim(original, reconstructed, max_val=1.0))
    return mse + 0.1 * quality_loss


def residual_block(tensor, channels, kernel):
    skip = tensor
    x = layers.Conv2D(channels, kernel, padding="same")(tensor)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(channels, kernel, padding="same")(x)
    x = layers.BatchNormalization()(x)
    if tensor.shape[-1] != channels:
        skip = layers.Conv2D(channels, 1, padding="same")(tensor)
        skip = layers.BatchNormalization()(skip)
    return layers.Activation("relu")(layers.Add()([x, skip]))


def build_models(bits, quantization="ste", loss="combined"):
    if quantization not in ("ste", "noise") or loss not in ("combined", "mse"):
        raise ValueError("Unknown quantization or loss")
    image = keras.Input((IMAGE_SIZE, IMAGE_SIZE, 3))
    x = layers.Conv2D(128, 7, padding="same")(image)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = residual_block(x, 128, 5)
    x = layers.AveragePooling2D(2, padding="same")(x)
    x = residual_block(x, 32, 5)
    x = layers.AveragePooling2D(2, padding="same")(x)
    x = residual_block(x, LATENT_CHANNELS, 3)
    latent = layers.AveragePooling2D(2, padding="same")(x)
    encoder = keras.Model(image, latent, name="encoder")

    encoded = keras.Input((LATENT_SIZE, LATENT_SIZE, LATENT_CHANNELS))
    x = encoded
    for channels, kernel in ((16, 3), (32, 5), (128, 7)):
        x = layers.UpSampling2D(2)(x)
        x = layers.Conv2D(channels, kernel, padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
    decoded = layers.Conv2D(3, 3, activation="sigmoid", padding="same")(x)
    decoder = keras.Model(encoded, decoded, name="decoder")

    quantizer = HardQuantizer(bits) if quantization == "ste" else NoiseQuantizer(bits)
    autoencoder = keras.Model(image, decoder(quantizer(encoder(image))))
    objective = reconstruction_loss if loss == "combined" else keras.losses.MeanSquaredError()
    autoencoder.compile(optimizer=keras.optimizers.Adam(1e-4), loss=objective)
    return autoencoder, encoder, decoder
