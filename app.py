import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

try:
    import cv2
except ModuleNotFoundError:
    cv2 = None


DEFAULT_IMAGE_SIZE = 128
DEFAULT_BATCH_SIZE = 32
DEFAULT_EPOCHS = 15
DEFAULT_MODEL_PATH = "models/blur_mask_cnn.keras"
DEFAULT_LABELS_PATH = "models/labels.json"
DEFAULT_CHECKPOINT_DIR = "models/checkpoints"
DEFAULT_LOG_DIR = "models/logs"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be 1 or greater")
    return number


def build_cnn_model(image_size: int) -> keras.Model:
    inputs = keras.Input(shape=(image_size, image_size, 3))

    x = layers.Rescaling(1.0 / 255)(inputs)
    x = layers.RandomFlip("horizontal")(x)
    x = layers.RandomRotation(0.08)(x)
    x = layers.RandomZoom(0.10)(x)
    x = layers.RandomContrast(0.10)(x)

    for filters in (32, 64, 128):
        x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D()(x)
        x = layers.Dropout(0.20)(x)

    x = layers.Conv2D(256, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.45)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.30)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    model = keras.Model(inputs, outputs, name="blur_mask_cnn")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy", keras.metrics.Precision(name="precision"), keras.metrics.Recall(name="recall")],
    )
    return model


def make_dataset(directory: Path, image_size: int, batch_size: int, shuffle: bool) -> tf.data.Dataset:
    return keras.utils.image_dataset_from_directory(
        directory,
        labels="inferred",
        label_mode="binary",
        image_size=(image_size, image_size),
        batch_size=batch_size,
        shuffle=shuffle,
    )


def count_images_by_class(directory: Path, class_names: list[str]) -> dict[str, int]:
    counts = {}
    for class_name in class_names:
        class_dir = directory / class_name
        counts[class_name] = sum(
            1
            for image_path in class_dir.rglob("*")
            if image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTENSIONS
        )
    return counts


def make_class_weight(train_dir: Path, class_names: list[str]) -> dict[int, float]:
    counts = count_images_by_class(train_dir, class_names)
    total_images = sum(counts.values())
    class_total = len(class_names)

    if total_images == 0:
        return {}

    weights = {}
    for index, class_name in enumerate(class_names):
        count = counts[class_name]
        if count == 0:
            continue
        weights[index] = total_images / (class_total * count)
    return weights


def build_training_callbacks(
    model_path: Path,
    checkpoint_dir: Path,
    csv_log_path: Path,
    tensorboard_log_dir: Path,
    append_log: bool,
    patience: int,
    use_tensorboard: bool,
) -> list[keras.callbacks.Callback]:
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            filepath=model_path,
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
            verbose=1,
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_dir / "epoch_{epoch:02d}_valacc_{val_accuracy:.4f}.keras"),
            save_best_only=False,
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=patience,
            restore_best_weights=True,
            mode="max",
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            patience=2,
            factor=0.3,
            min_lr=1e-6,
            verbose=1,
        ),
        keras.callbacks.CSVLogger(csv_log_path, append=append_log),
    ]

    if use_tensorboard:
        callbacks.append(keras.callbacks.TensorBoard(log_dir=tensorboard_log_dir))

    return callbacks


def train(args: argparse.Namespace) -> None:
    train_dir = Path(args.train_dir)
    test_dir = Path(args.test_dir)
    model_path = Path(args.model_path)
    labels_path = Path(args.labels_path)
    checkpoint_dir = Path(args.checkpoint_dir)
    log_dir = Path(args.log_dir)
    csv_log_path = log_dir / "training_metrics.csv"
    history_path = log_dir / "training_history.json"

    train_ds = make_dataset(train_dir, args.image_size, args.batch_size, shuffle=True)
    test_ds = make_dataset(test_dir, args.image_size, args.batch_size, shuffle=False)

    class_names = train_ds.class_names
    model_path.parent.mkdir(parents=True, exist_ok=True)
    labels_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    labels_path.write_text(json.dumps({"class_names": class_names}, indent=2), encoding="utf-8")

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.cache().prefetch(autotune)
    test_ds = test_ds.cache().prefetch(autotune)

    model = build_cnn_model(args.image_size)
    model.summary()
    class_weight = make_class_weight(train_dir, class_names) if args.class_weights else None
    if class_weight:
        print("Using class weights:", {class_names[index]: round(weight, 4) for index, weight in class_weight.items()})

    callbacks = build_training_callbacks(
        model_path=model_path,
        checkpoint_dir=checkpoint_dir,
        csv_log_path=csv_log_path,
        tensorboard_log_dir=log_dir / "tensorboard",
        append_log=args.append_log,
        patience=args.patience,
        use_tensorboard=args.tensorboard,
    )

    history = model.fit(
        train_ds,
        validation_data=test_ds,
        epochs=args.epochs,
        callbacks=callbacks,
        class_weight=class_weight,
    )

    metrics = model.evaluate(test_ds, return_dict=True)
    model.save(model_path)
    history_path.write_text(json.dumps(history.history, indent=2), encoding="utf-8")

    print("\nSaved model:", model_path)
    print("Saved labels:", labels_path)
    print("Saved epoch checkpoints:", checkpoint_dir)
    print("Saved CSV training log:", csv_log_path)
    print("Saved JSON training history:", history_path)
    if args.tensorboard:
        print("Saved TensorBoard logs:", log_dir / "tensorboard")
    print("Class order:", class_names)
    print("Test metrics:")
    for name, value in metrics.items():
        print(f"  {name}: {value:.4f}")


def load_class_names(labels_path: Path) -> list[str]:
    if labels_path.exists():
        labels_data = json.loads(labels_path.read_text(encoding="utf-8"))
        return labels_data["class_names"]
    return ["with_mask", "without_mask"]


def predict(args: argparse.Namespace) -> None:
    model_path = Path(args.model_path)
    labels_path = Path(args.labels_path)
    image_path = Path(args.image)

    class_names = load_class_names(labels_path)
    model = keras.models.load_model(model_path)

    image = keras.utils.load_img(image_path, target_size=(args.image_size, args.image_size))
    image_array = keras.utils.img_to_array(image)
    image_batch = tf.expand_dims(image_array, axis=0)

    probability_for_class_1 = float(model.predict(image_batch, verbose=0)[0][0])
    predicted_index = 1 if probability_for_class_1 >= args.threshold else 0
    predicted_label = class_names[predicted_index]
    confidence = probability_for_class_1 if predicted_index == 1 else 1.0 - probability_for_class_1

    print(f"Prediction: {predicted_label}")
    print(f"Confidence: {confidence:.2%}")
    print(f"Class order: {class_names}")


def enhance_frame(frame: np.ndarray) -> np.ndarray:
    require_opencv()
    ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
    y_channel, cr_channel, cb_channel = cv2.split(ycrcb)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    y_channel = clahe.apply(y_channel)
    contrast_frame = cv2.cvtColor(cv2.merge((y_channel, cr_channel, cb_channel)), cv2.COLOR_YCrCb2BGR)

    blurred_frame = cv2.GaussianBlur(contrast_frame, (0, 0), sigmaX=1.2)
    sharpened_frame = cv2.addWeighted(contrast_frame, 1.6, blurred_frame, -0.6, 0)
    return cv2.fastNlMeansDenoisingColored(sharpened_frame, None, 4, 4, 7, 21)


def predict_frame(
    model: keras.Model,
    frame: np.ndarray,
    image_size: int,
    threshold: float,
    class_names: list[str],
) -> tuple[str, float]:
    require_opencv()
    resized_frame = cv2.resize(frame, (image_size, image_size), interpolation=cv2.INTER_AREA)
    rgb_frame = cv2.cvtColor(resized_frame, cv2.COLOR_BGR2RGB)
    image_batch = np.expand_dims(rgb_frame.astype(np.float32), axis=0)

    probability_for_class_1 = float(model.predict(image_batch, verbose=0)[0][0])
    predicted_index = 1 if probability_for_class_1 >= threshold else 0
    predicted_label = class_names[predicted_index]
    confidence = probability_for_class_1 if predicted_index == 1 else 1.0 - probability_for_class_1
    return predicted_label, confidence


def load_face_detector():
    require_opencv()
    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(str(cascade_path))
    if detector.empty():
        raise RuntimeError(f"Could not load OpenCV face detector: {cascade_path}")
    return detector


def find_largest_face(frame: np.ndarray, detector, padding: float) -> tuple[np.ndarray, tuple[int, int, int, int] | None]:
    require_opencv()
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(
        gray_frame,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(60, 60),
    )

    if len(faces) == 0:
        return frame, None

    x, y, width, height = max(faces, key=lambda face: face[2] * face[3])
    pad_x = int(width * padding)
    pad_y = int(height * padding)
    start_x = max(0, x - pad_x)
    start_y = max(0, y - pad_y)
    end_x = min(frame.shape[1], x + width + pad_x)
    end_y = min(frame.shape[0], y + height + pad_y)

    return frame[start_y:end_y, start_x:end_x], (start_x, start_y, end_x, end_y)


def require_opencv() -> None:
    if cv2 is None:
        raise RuntimeError("OpenCV is required for live mode. Install it with: pip install -r requirements.txt")


def live(args: argparse.Namespace) -> None:
    require_opencv()
    model_path = Path(args.model_path)
    labels_path = Path(args.labels_path)

    class_names = load_class_names(labels_path)
    model = keras.models.load_model(model_path)
    face_detector = load_face_detector() if args.face_detect else None

    capture = cv2.VideoCapture(args.camera)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open camera index {args.camera}.")

    if args.width:
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    if args.height:
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    predicted_label = "starting"
    confidence = 0.0
    frame_count = 0

    print("Live mode started. Press q in the camera window to quit.")
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                print("Could not read frame from camera.")
                break

            if args.flip:
                frame = cv2.flip(frame, 1)

            display_frame = enhance_frame(frame) if args.enhance else frame.copy()
            prediction_frame = display_frame
            face_box = None
            if face_detector is not None:
                _, face_box = find_largest_face(frame, face_detector, args.face_padding)
                if face_box is not None:
                    start_x, start_y, end_x, end_y = face_box
                    prediction_frame = display_frame[start_y:end_y, start_x:end_x]

            if frame_count % args.prediction_interval == 0:
                predicted_label, confidence = predict_frame(
                    model,
                    prediction_frame,
                    args.image_size,
                    args.threshold,
                    class_names,
                )
            frame_count += 1

            status = f"{predicted_label}: {confidence:.1%}"
            enhancement_status = "enhanced" if args.enhance else "raw"
            if face_box is not None:
                start_x, start_y, end_x, end_y = face_box
                cv2.rectangle(display_frame, (start_x, start_y), (end_x, end_y), (0, 255, 255), 2)
            cv2.rectangle(display_frame, (0, 0), (display_frame.shape[1], 70), (0, 0, 0), -1)
            cv2.putText(display_frame, status, (18, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 0), 2)
            cv2.putText(
                display_frame,
                f"{enhancement_status} | q: quit",
                (18, 58),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (230, 230, 230),
                1,
            )

            cv2.imshow("Blur Mask Live", display_frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and use a CNN mask detector for blurred images.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Train on merged_dataset/train and evaluate on merged_dataset/test.")
    train_parser.add_argument("--train-dir", default="merged_dataset/train")
    train_parser.add_argument("--test-dir", default="merged_dataset/test")
    train_parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    train_parser.add_argument("--labels-path", default=DEFAULT_LABELS_PATH)
    train_parser.add_argument("--checkpoint-dir", default=DEFAULT_CHECKPOINT_DIR)
    train_parser.add_argument("--log-dir", default=DEFAULT_LOG_DIR)
    train_parser.add_argument("--image-size", type=int, default=DEFAULT_IMAGE_SIZE)
    train_parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    train_parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    train_parser.add_argument("--patience", type=int, default=4)
    train_parser.add_argument("--class-weights", action=argparse.BooleanOptionalAction, default=True)
    train_parser.add_argument("--append-log", action="store_true", help="Append to the existing CSV log instead of replacing it.")
    train_parser.add_argument("--tensorboard", action="store_true", help="Also save TensorBoard logs. Requires tensorboard to be installed.")
    train_parser.set_defaults(func=train)

    predict_parser = subparsers.add_parser("predict", help="Predict mask/no-mask for one blurred image.")
    predict_parser.add_argument("image", help="Path to the image to classify.")
    predict_parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    predict_parser.add_argument("--labels-path", default=DEFAULT_LABELS_PATH)
    predict_parser.add_argument("--image-size", type=int, default=DEFAULT_IMAGE_SIZE)
    predict_parser.add_argument("--threshold", type=float, default=0.5)
    predict_parser.set_defaults(func=predict)

    live_parser = subparsers.add_parser("live", help="Run live webcam mask detection with optional enhancement.")
    live_parser.add_argument("--camera", type=int, default=0, help="Camera index to open.")
    live_parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    live_parser.add_argument("--labels-path", default=DEFAULT_LABELS_PATH)
    live_parser.add_argument("--image-size", type=int, default=DEFAULT_IMAGE_SIZE)
    live_parser.add_argument("--threshold", type=float, default=0.5)
    live_parser.add_argument("--prediction-interval", type=positive_int, default=3, help="Predict every N frames.")
    live_parser.add_argument("--width", type=int, default=0, help="Requested camera width. Use 0 for default.")
    live_parser.add_argument("--height", type=int, default=0, help="Requested camera height. Use 0 for default.")
    live_parser.add_argument("--flip", action=argparse.BooleanOptionalAction, default=True)
    live_parser.add_argument("--enhance", action=argparse.BooleanOptionalAction, default=True)
    live_parser.add_argument("--face-detect", action=argparse.BooleanOptionalAction, default=True)
    live_parser.add_argument("--face-padding", type=float, default=0.25)
    live_parser.set_defaults(func=live)

    return parser.parse_args()


if __name__ == "__main__":
    parsed_args = parse_args()
    parsed_args.func(parsed_args)
