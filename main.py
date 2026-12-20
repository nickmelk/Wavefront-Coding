# Wavefront Coding
# Copyright (C) 2026 Mykola Melnyk


from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np


INPUT_IMAGE = Path("usaf_1951.png")
OUTPUT_DIR = Path("out")

OBJECT_DISTANCES_MM = [5, 7, 9, 11, 13, 15]
RANDOM_SEED = 7
NOISE_STD = 2.0 / 255.0
WIENER_K = 0.005
FOCUS_OBJECT_DISTANCE_MM = 15


def read_object_image(filename):
    image = cv2.imread(str(filename), cv2.IMREAD_GRAYSCALE)
    return image.astype(np.float64) / 255.0


def read_otf(path, distance, has_imag=True):
    real = np.loadtxt(f"{path}/real/otf_{distance}_mm.txt")
    imag = (np.loadtxt(f"{path}/imag/otf_{distance}_mm.txt")
            if has_imag else np.zeros(real.shape))
    otf = real + 1j * imag
    return np.fft.ifftshift(otf)


def blur_image(image, otf, noise_std=0.0, rng=None):
    image = np.asarray(image, dtype=np.float64)
    otf = np.asarray(otf, dtype=np.complex128)
    blurred = np.fft.ifft2(np.fft.fft2(image) * otf).real

    if noise_std > 0.0:
        if rng is None:
            rng = np.random.default_rng()
        blurred += rng.normal(0.0, noise_std, image.shape)

    return blurred


def wiener_deconvolution(blurred, otf, k):
    blurred = np.asarray(blurred, dtype=np.float64)
    otf = np.asarray(otf, dtype=np.complex128)

    image_transform = np.fft.fft2(blurred)
    filter_function = np.conj(otf) / (np.abs(otf)**2 + k)

    return np.fft.ifft2(image_transform * filter_function).real


def save_image(filename, image):
    image = np.clip(image, 0.0, 1.0)
    image_u8 = np.round(image * 255.0).astype(np.uint8)
    cv2.imwrite(str(filename), image_u8)


def display_results(data1, data2, row_titles, figure_title):
    fig, axes = plt.subplots(
        2, len(OBJECT_DISTANCES_MM), figsize=(10, 4), constrained_layout=True
    )

    for i in range(2):
        row_data = data1 if i == 0 else data2
        for j in range(len(OBJECT_DISTANCES_MM)):
            axes[i, j].imshow(row_data[j], cmap="gray", vmin=0.0, vmax=1.0)
            axes[i, j].axis("off")
            axes[i, j].set_title(
                f"{OBJECT_DISTANCES_MM[j]} мм", fontsize=14, pad=4
            )
        axes[i, 0].text(
            -0.1, 0.5, row_titles[i], transform=axes[i, 0].transAxes,
            fontsize=14, rotation=90, ha="center", va="center"
        )

    fig.suptitle(figure_title, fontsize=14)
    plt.show()


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    image = read_object_image(INPUT_IMAGE)
    rng = np.random.default_rng(RANDOM_SEED)

    reference_raw_otf = read_otf("otf", FOCUS_OBJECT_DISTANCE_MM, False)
    reference_filter_otf = read_otf("otf_filter", FOCUS_OBJECT_DISTANCE_MM)

    otf_raw_data = []
    otf_filter_data = []
    raw_data = []
    filter_data = []
    restored_raw_data = []
    restored_filter_data = []

    for object_distance in OBJECT_DISTANCES_MM:
        otf_raw = read_otf("otf", object_distance, False)
        otf_filter = read_otf("otf_filter", object_distance)

        raw = blur_image(image, otf_raw, NOISE_STD, rng)
        filter = blur_image(image, otf_filter, NOISE_STD, rng)

        restored = wiener_deconvolution(
            raw, reference_raw_otf, WIENER_K
        )
        restored_filter = wiener_deconvolution(
            filter, reference_filter_otf, WIENER_K
        )

        save_image(
            OUTPUT_DIR / f"otf_{object_distance}_mm.png",
            np.fft.fftshift(np.abs(otf_raw))
        )
        save_image(
            OUTPUT_DIR / f"otf_filter_{object_distance}_mm.png",
            np.fft.fftshift(np.abs(otf_filter))
        )
        save_image(
            OUTPUT_DIR / f"raw_{object_distance}_mm.png",
            raw
        )
        save_image(
            OUTPUT_DIR / f"restored_{object_distance}_mm.png",
            restored
        )
        save_image(
            OUTPUT_DIR / f"raw_filter_{object_distance}_mm.png",
            filter
        )
        save_image(
            OUTPUT_DIR / f"restored_filter_{object_distance}_mm.png",
            restored_filter
        )

        otf_raw_data.append(np.fft.fftshift(np.abs(otf_raw)))
        otf_filter_data.append(np.fft.fftshift(np.abs(otf_filter)))

        raw_data.append(raw)
        filter_data.append(filter)

        restored_raw_data.append(restored)
        restored_filter_data.append(restored_filter)

    display_results(
        otf_raw_data, otf_filter_data,
        ("Без фільра", "З фільтром"), "Оптична передавальна функція"
    )
    display_results(
        raw_data, restored_raw_data,
        ("До відновлення", "Після відновлення"), "Система без фільтра"
    )
    display_results(
        filter_data, restored_filter_data,
        ("До відновлення", "Після відновлення"), "Система з фільтром"
    )


if __name__ == "__main__":
    main()
