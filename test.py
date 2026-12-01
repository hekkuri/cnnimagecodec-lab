"""Compare the baseline, improved codec and JPEG on the fixed test images."""

import csv
import io
import json
import struct
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
from PIL import Image
from scipy.interpolate import PchipInterpolator
from skimage.metrics import structural_similarity
from tensorflow import keras

import CNNImageCodec as baseline
from improved_codec import IMAGE_SIZE, LATENT_SIZE, image_paths, load_images, quantize_numpy


def bd_rate_pchip(baseline_bpp, baseline_ssim, improved_bpp, improved_ssim,
                  rate_min=0.2, rate_max=0.9):
    """BD-Rate over shared SSIM and the codec's 0.2–0.9 bpp operating range."""
    old_r = np.asarray(baseline_bpp, dtype=float)
    new_r = np.asarray(improved_bpp, dtype=float)
    old_q = np.asarray(baseline_ssim, dtype=float)
    new_q = np.asarray(improved_ssim, dtype=float)
    if np.any(np.diff(old_q) <= 0) or np.any(np.diff(new_q) <= 0):
        raise ValueError("SSIM points must increase with bit depth")
    if np.any(np.diff(old_r) <= 0) or np.any(np.diff(new_r) <= 0):
        raise ValueError("bpp points must increase with bit depth")

    def quality_limits(rates, qualities):
        if rates[-1] <= rate_min or rates[0] >= rate_max:
            raise ValueError("curve does not enter requested bpp range")
        quality_by_rate = PchipInterpolator(rates, qualities)
        low = float(quality_by_rate(rate_min)) if rates[0] < rate_min else qualities[0]
        high = float(quality_by_rate(rate_max)) if rates[-1] > rate_max else qualities[-1]
        return low, high

    old_low, old_high = quality_limits(old_r, old_q)
    new_low, new_high = quality_limits(new_r, new_q)
    lower = max(old_low, new_low)
    upper = min(old_high, new_high)
    if lower >= upper:
        raise ValueError("SSIM ranges do not overlap within requested bpp range")
    old_curve = PchipInterpolator(old_q, np.log(old_r))
    new_curve = PchipInterpolator(new_q, np.log(new_r))
    log_rate_difference = (new_curve.integrate(lower, upper) - old_curve.integrate(lower, upper)) / (upper - lower)
    return float(np.expm1(log_rate_difference) * 100)


def configure_coder(bits):
    baseline.ALPHABET_SIZE = 1 << bits
    baseline.CONTEX_SIZE = baseline.ALPHABET_SIZE * baseline.n3M1
    baseline.freqs = np.ones((baseline.CONTEX_SIZE, baseline.ALPHABET_SIZE + 1), dtype=np.int64)
    baseline.cumfreqs = np.zeros(baseline.ALPHABET_SIZE + 1, dtype=np.int64)


def codec_result(image, encoder, decoder, bits, path, improved):
    latent = encoder.predict(image[None], verbose=0)
    symbols, scale = quantize_numpy(latent, bits)
    header = struct.pack("<f", float(scale[0, 0, 0, 0])) if improved else b""
    baseline.EntropyEncoder(path, symbols[0], LATENT_SIZE, LATENT_SIZE, baseline.n3M1, header=header)
    decoded_symbols = baseline.EntropyDecoder(path, LATENT_SIZE, LATENT_SIZE, baseline.n3M1,
                                               header_bytes=len(header))
    if not np.array_equal(decoded_symbols, symbols[0]):
        raise RuntimeError(f"Arithmetic coding roundtrip failed: {path}")
    decoded_scale = struct.unpack("<f", path.read_bytes()[:4])[0] if improved else float(scale[0, 0, 0, 0])
    restored = (decoded_symbols.astype(np.float32) + 0.5) * decoded_scale / (1 << bits)
    reconstructed = decoder.predict(restored[None], verbose=0)[0]
    return path.stat().st_size * 8 / (IMAGE_SIZE * IMAGE_SIZE), np.clip(reconstructed, 0, 1)


def jpeg_near_bpp(image, target_bpp):
    source = Image.fromarray(np.rint(image * 255).astype(np.uint8), "RGB")
    best = None
    for quality in range(1, 101):
        stream = io.BytesIO()
        source.save(stream, format="JPEG", quality=quality)
        bpp = len(stream.getvalue()) * 8 / (IMAGE_SIZE * IMAGE_SIZE)
        if best is None or abs(bpp - target_bpp) < abs(best[0] - target_bpp):
            best = (bpp, stream.getvalue())
    with Image.open(io.BytesIO(best[1])) as decoded:
        return best[0], np.asarray(decoded.convert("RGB"), dtype=np.float32) / 255.0


def mean_ssim(original, reconstructed):
    return float(np.mean([
        structural_similarity(original[:, :, channel], reconstructed[:, :, channel], data_range=1.0)
        for channel in range(3)
    ]))


def save_comparison(images, output):
    columns = len(images)
    fig, axes = plt.subplots(4, columns, figsize=(3 * columns, 11), squeeze=False)
    for column, item in enumerate(images):
        for row, key in enumerate(("raw", "baseline", "improved", "jpeg")):
            axes[row, column].imshow(item[key])
            axes[row, column].axis("off")
            if row == 0:
                axes[row, column].set_title(item["name"])
            else:
                axes[row, column].set_title(f"SSIM={item[key + '_ssim']:.3f}  bpp={item[key + '_bpp']:.3f}", fontsize=9)
    for row, name in enumerate(("RAW", "AE", "NEW", "JPEG")):
        fig.text(0.015, 1 - (row + 0.5) / 4, name, va="center", fontsize=11)
    fig.tight_layout(rect=(0.05, 0, 1, 1))
    fig.savefig(output, dpi=150)
    plt.close(fig)


def main():
    root = Path(__file__).parent
    output_dir = root / "results"
    paths = image_paths(root / "test")[:20]
    if len(paths) != 20:
        raise ValueError("Expected 20 test images")
    images = load_images(paths)
    output_dir.mkdir(exist_ok=True)
    stream_dir = output_dir / "bitstreams"
    stream_dir.mkdir(exist_ok=True)
    decoded_dir = output_dir / "decoded"
    decoded_dir.mkdir(exist_ok=True)
    rows = []
    comparisons = []
    summary = {}

    for bits in range(1, 5):
        configure_coder(bits)
        old_encoder = keras.models.load_model(root / "models" / f"encoder_1_{bits}.h5", compile=False)
        old_decoder = keras.models.load_model(root / "models" / f"decoder_1_{bits}.h5", compile=False)
        new_encoder = keras.models.load_model(root / "models" / "improved" / f"encoder_{bits}.h5", compile=False)
        new_decoder = keras.models.load_model(root / "models" / "improved" / f"decoder_{bits}.h5", compile=False)
        current = []
        for index, (path, image) in enumerate(zip(paths, images)):
            old_bpp, old_image = codec_result(image, old_encoder, old_decoder, bits,
                                              stream_dir / f"baseline_b{bits}_{path.stem}.bin", False)
            new_bpp, new_image = codec_result(image, new_encoder, new_decoder, bits,
                                              stream_dir / f"improved_b{bits}_{path.stem}.bin", True)
            Image.fromarray(np.rint(new_image * 255).astype(np.uint8), "RGB").save(
                decoded_dir / f"improved_b{bits}_{path.stem}.png")
            jpeg_bpp, jpeg_image = jpeg_near_bpp(image, new_bpp)
            row = {
                "bits": bits, "image": path.name,
                "baseline_bpp": old_bpp, "baseline_ssim": mean_ssim(image, old_image),
                "improved_bpp": new_bpp, "improved_ssim": mean_ssim(image, new_image),
                "jpeg_bpp": jpeg_bpp, "jpeg_ssim": mean_ssim(image, jpeg_image),
            }
            rows.append(row)
            current.append(row)
            if bits == 2 and index < 5:
                comparisons.append({"name": path.name, "raw": image, "baseline": old_image,
                                    "improved": new_image, "jpeg": jpeg_image,
                                    **{key: row[key] for key in (
                                        "baseline_bpp", "baseline_ssim", "improved_bpp", "improved_ssim",
                                        "jpeg_bpp", "jpeg_ssim")}})
            print(f"b={bits} {path.name}: baseline {old_bpp:.3f}/{row['baseline_ssim']:.3f}, "
                  f"improved {new_bpp:.3f}/{row['improved_ssim']:.3f}, "
                  f"JPEG {jpeg_bpp:.3f}/{row['jpeg_ssim']:.3f}")
        summary[bits] = {key: float(np.mean([row[key] for row in current]))
                         for key in ("baseline_bpp", "baseline_ssim", "improved_bpp", "improved_ssim",
                                     "jpeg_bpp", "jpeg_ssim")}

    with (output_dir / "metrics.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    save_comparison(comparisons, output_dir / "comparison.png")

    points = [summary[bits] for bits in sorted(summary)]
    fig, ax = plt.subplots(figsize=(8, 5))
    for label, prefix in (("Baseline AE", "baseline"), ("Improved AE", "improved"), ("JPEG", "jpeg")):
        ax.plot([point[f"{prefix}_bpp"] for point in points],
                [point[f"{prefix}_ssim"] for point in points], marker="o", label=label)
    ax.set(xlabel="bpp", ylabel="Mean SSIM")
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "rd-performance.png", dpi=200)
    plt.close(fig)

    old = ([point["baseline_bpp"] for point in points], [point["baseline_ssim"] for point in points])
    new = ([point["improved_bpp"] for point in points], [point["improved_ssim"] for point in points])
    summary["bd_rate_percent"] = bd_rate_pchip(*old, *new)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved results to {output_dir}")


if __name__ == "__main__":
    main()
