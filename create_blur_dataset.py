import os
import random

import cv2
import numpy as np


SOURCE_DATASET = "data"
BLUR_DATASET = "blur_dataset"
CLASSES = ["with_mask", "without_mask"]
SPLITS = ["train", "test"]

GAUSSIAN_BLUR_KERNELS = [5, 11, 17]
MOTION_BLUR_KERNELS = [7, 15, 25]
NOISE_MEAN = 0
NOISE_STD = 15


def add_gaussian_noise(image):
    noise = np.random.normal(NOISE_MEAN, NOISE_STD, image.shape).astype(np.float32)
    noisy_image = image.astype(np.float32) + noise
    noisy_image = np.clip(noisy_image, 0, 255)
    return noisy_image.astype(np.uint8)


def apply_gaussian_blur(image, kernel_size):
    return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)


def apply_motion_blur(image, kernel_size):
    kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
    kernel[kernel_size // 2, :] = 1.0
    kernel = kernel / kernel_size
    return cv2.filter2D(image, -1, kernel)


def save_augmented_image(output_folder, original_name, blur_type, intensity, image):
    name, _ = os.path.splitext(original_name)
    output_name = f"{blur_type}_{intensity}_{name}.jpg"
    output_path = os.path.join(output_folder, output_name)
    cv2.imwrite(output_path, image)


def create_blur_dataset():
    random.seed(42)
    np.random.seed(42)

    for split in SPLITS:
        for class_name in CLASSES:
            input_folder = os.path.join(SOURCE_DATASET, split, class_name)
            output_folder = os.path.join(BLUR_DATASET, split, class_name)
            os.makedirs(output_folder, exist_ok=True)

            if not os.path.exists(input_folder):
                print(f"Folder not found: {input_folder}")
                continue

            for file_name in os.listdir(input_folder):
                input_path = os.path.join(input_folder, file_name)

                if not file_name.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue

                image = cv2.imread(input_path)
                if image is None:
                    print(f"Could not read image: {input_path}")
                    continue

                for kernel_size in GAUSSIAN_BLUR_KERNELS:
                    blurred_image = apply_gaussian_blur(image, kernel_size)
                    noisy_blurred_image = add_gaussian_noise(blurred_image)
                    save_augmented_image(
                        output_folder,
                        file_name,
                        "gaussian_blur",
                        kernel_size,
                        noisy_blurred_image,
                    )

                for kernel_size in MOTION_BLUR_KERNELS:
                    blurred_image = apply_motion_blur(image, kernel_size)
                    noisy_blurred_image = add_gaussian_noise(blurred_image)
                    save_augmented_image(
                        output_folder,
                        file_name,
                        "motion_blur",
                        kernel_size,
                        noisy_blurred_image,
                    )

            print(f"Done: {split}/{class_name}")

    print("Blur dataset is ready.")


if __name__ == "__main__":
    create_blur_dataset()
