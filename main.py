#!/usr/bin/env python3

import argparse
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence
from yaspin import yaspin
from yaspin.spinners import Spinners




ROOT = Path(__file__).resolve().parent
MODEL_NAME 		= "yolo26n-fasteners05"
MODEL_PATH 		= ROOT / "models/yolo26n-fasteners05/model_12748.mud"
DATASET_PATH 	= ROOT / "dataset/fasteners-manual-b4c80c89"
IMAGE_PATH 		= DATASET_PATH / "images/val"
LABEL_PATH 		= DATASET_PATH / "labels/val"


@dataclass(frozen=True)
class GroundTruth:
	class_id: int
	box: tuple[float, float, float, float]


@dataclass(frozen=True)
class Prediction:
	class_id: int
	score: float
	box: tuple[float, float, float, float]


def box_iou(
	box_a: tuple[float, float, float, float],
	box_b: tuple[float, float, float, float],
) -> float:
	"""IoU for boxes in xyxy format."""
	ax1, ay1, ax2, ay2 = box_a
	bx1, by1, bx2, by2 = box_b
	intersection_width = max(0.0, min(ax2, bx2) - max(ax1, bx1))
	intersection_height = max(0.0, min(ay2, by2) - max(ay1, by1))
	intersection = intersection_width * intersection_height
	area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
	area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
	union = area_a + area_b - intersection
	return intersection / union if union > 0 else 0.0


def load_ground_truths(label_path: Path, width: int, height: int) -> list[GroundTruth]:
	ground_truths = []
	if not label_path.is_file():
		return ground_truths

	for line in label_path.read_text(encoding="utf-8").splitlines():
		parts = line.split()
		if len(parts) != 5:
			continue
		class_id = int(parts[0])
		center_x, center_y, box_width, box_height = map(float, parts[1:])
		x1 = (center_x - box_width / 2.0) * width
		y1 = (center_y - box_height / 2.0) * height
		x2 = (center_x + box_width / 2.0) * width
		y2 = (center_y + box_height / 2.0) * height
		ground_truths.append(GroundTruth(class_id, (x1, y1, x2, y2)))
	return ground_truths


def object_field(obj: object, *names: str, default: object = None) -> object:
	for name in names:
		if hasattr(obj, name):
			value = getattr(obj, name)
			if callable(value):
				value = value()
			if value is not None:
				return value
	return default


def prediction_from_object(obj: object, width: int, height: int) -> Prediction | None:
	class_id = object_field(obj, "class_id", "category_id", "label", default=0)
	score = object_field(obj, "score", "confidence", "conf", default=0.0)

	x = object_field(obj, "x")
	y = object_field(obj, "y")
	box_width = object_field(obj, "w", "width")
	box_height = object_field(obj, "h", "height")
	if x is not None and y is not None and box_width is not None and box_height is not None:
		x1 = float(x)
		y1 = float(y)
		box = (x1, y1, x1 + float(box_width), y1 + float(box_height))
	else:
		x1 = object_field(obj, "x1", "left")
		y1 = object_field(obj, "y1", "top")
		x2 = object_field(obj, "x2", "right")
		y2 = object_field(obj, "y2", "bottom")
		if None in (x1, y1, x2, y2):
			rect = object_field(obj, "rect")
			if rect is not None:
				rect_values = tuple(rect)
				if len(rect_values) >= 4:
					x1, y1, x2, y2 = rect_values[:4]
			else:
				return None
		box = (float(x1), float(y1), float(x2), float(y2))

	# Some Maix builds expose source-space boxes larger than the image size.
	if max(box[2], box[3]) <= 1.5:
		box = (
			box[0] * width,
			box[1] * height,
			box[2] * width,
			box[3] * height,
		)

	return Prediction(int(class_id), float(score), box)


def average_precision(
	predictions: Sequence[Prediction],
	ground_truths: Sequence[GroundTruth],
	class_id: int,
	iou_threshold: float,
) -> tuple[float, float, float]:
	class_predictions = sorted(
		(pred for pred in predictions if pred.class_id == class_id),
		key=lambda pred: pred.score,
		reverse=True,
	)
	class_ground_truths = [gt for gt in ground_truths if gt.class_id == class_id]
	if not class_ground_truths:
		return 0.0, 0.0, 0.0

	gt_matched = [False] * len(class_ground_truths)
	true_positives = []
	false_positives = []

	for prediction in class_predictions:
		best_index = -1
		best_iou = 0.0
		for index, ground_truth in enumerate(class_ground_truths):
			iou = box_iou(prediction.box, ground_truth.box)
			if iou > best_iou:
				best_iou = iou
				best_index = index

		if best_iou >= iou_threshold and not gt_matched[best_index]:
			true_positives.append(1)
			false_positives.append(0)
			gt_matched[best_index] = True
		else:
			true_positives.append(0)
			false_positives.append(1)

	cumulative_tp = 0
	cumulative_fp = 0
	recalls = []
	precisions = []
	for is_true_positive, is_false_positive in zip(true_positives, false_positives):
		cumulative_tp += is_true_positive
		cumulative_fp += is_false_positive
		recalls.append(cumulative_tp / len(class_ground_truths))
		precisions.append(cumulative_tp / (cumulative_tp + cumulative_fp))

	# 101-point interpolated precision, matching the COCO convention.
	interpolated = 0.0
	for recall_level in [index / 100.0 for index in range(101)]:
		interpolated += max(
			(precisions[index] for index in range(len(precisions)) if recalls[index] >= recall_level),
			default=0.0,
		)
	ap = interpolated / 101.0

	precision = cumulative_tp / (cumulative_tp + cumulative_fp) if cumulative_tp + cumulative_fp else 0.0
	recall = cumulative_tp / len(class_ground_truths)
	return ap, precision, recall


def evaluate(
	predictions: Sequence[Prediction],
	ground_truths: Sequence[GroundTruth],
) -> dict[str, float]:
	class_ids = sorted({gt.class_id for gt in ground_truths})
	if not class_ids:
		class_ids = sorted({pred.class_id for pred in predictions})

	precisions = []
	recalls = []
	ap50 = []
	ap50_95 = []
	for class_id in class_ids:
		_, precision, recall = average_precision(predictions, ground_truths, class_id, 0.5)
		precisions.append(precision)
		recalls.append(recall)
		class_ap50, _, _ = average_precision(predictions, ground_truths, class_id, 0.5)
		ap50.append(class_ap50)
		ap50_95.append(
			sum(
				average_precision(predictions, ground_truths, class_id, 0.50 + i * 0.05)[0]
				for i in range(10)
			)
			/ 10.0
		)

	return {
		"precision": sum(precisions) / len(precisions) if precisions else 0.0,
		"recall": sum(recalls) / len(recalls) if recalls else 0.0,
		"mAP50": sum(ap50) / len(ap50) if ap50 else 0.0,
		"mAP50-95": sum(ap50_95) / len(ap50_95) if ap50_95 else 0.0,
	}


def image_size(image_module: object, img: object) -> tuple[int, int]:
	width = object_field(img, "width")
	height = object_field(img, "height")
	size = object_field(img, "size")

	if callable(width):
		width = width()
	if callable(height):
		height = height()
	if callable(size):
		size = size()

	if isinstance(size, (tuple, list)) and len(size) >= 2:
		if width is None:
			width = size[0]
		if height is None:
			height = size[1]

	if width is not None and height is not None:
		return int(width), int(height)

	raise RuntimeError("Could not determine the loaded image dimensions")


def artifact_size_mb(path: Path) -> float:
	if path.is_dir():
		size = sum(file.stat().st_size for file in path.rglob("*") if file.is_file())
	else:
		size = sum(file.stat().st_size for file in path.parent.glob("*") if file.is_file() and file.suffix in {".mud", ".axmodel"})
	return size / (1024 * 1024)


def format_table(headers: Sequence[str], row: Sequence[object]) -> str:
	text = [str(value) for value in row]
	widths = [max(len(headers[index]), len(text[index])) for index in range(len(headers))]
	lines = [
		"| " + " | ".join(header.ljust(widths[index]) for index, header in enumerate(headers)) + " |",
		"|-" + "-|-".join("-" * width for width in widths) + "-|",
		"| " + " | ".join(text[index].ljust(widths[index]) for index in range(len(headers))) + " |",
	]
	return "\n".join(lines)


@yaspin(spinner=Spinners.dots, text="Benchmarking...", timer=True)
def benchmark(
	model_path: Path,
	image_dir: Path,
	label_dir: Path,
	confidence: float,
	iou_threshold: float,
) -> dict[str, object]:
	try:
		from maix import image, nn
	except ImportError as error:
		raise RuntimeError("The maix package is unavailable. Run this benchmark on a MaixCAM.") from error

	if not model_path.is_file():	raise FileNotFoundError(f"Model artifact not found: {model_path}")
	if not image_dir.is_dir():		raise FileNotFoundError(f"Image directory not found: {image_dir}")

	detector = nn.YOLO26(model=str(model_path), dual_buff=True)
	image_paths = sorted(
		path
		for path in image_dir.iterdir()
		if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
	)
	if not image_paths:
		raise FileNotFoundError(f"No images found in: {image_dir}")

	predictions: list[Prediction] = []
	ground_truths: list[GroundTruth] = []
	preprocess_times = []
	inference_times = []
	postprocess_times = []
	loaded_images = 0

	#  Inference on every image
	for image_path in image_paths:
		preprocess_start = time.perf_counter()
		try:
			img = image.load(str(image_path))
		except Exception as error:
			print(f"Warning: could not load {image_path.name}: {error}")
			continue
		width, height = image_size(image, img)
		preprocess_times.append((time.perf_counter() - preprocess_start) * 1000.0)

		inference_start = time.perf_counter()
		objects = detector.detect(img, conf_th=confidence, iou_th=iou_threshold)
		inference_times.append((time.perf_counter() - inference_start) * 1000.0)

		postprocess_start = time.perf_counter()
		label_path = label_dir / f"{image_path.stem}.txt"
		ground_truths.extend(load_ground_truths(label_path, width, height))
		for obj in objects:
			prediction = prediction_from_object(obj, width, height)
			if prediction is not None:
				predictions.append(prediction)
		postprocess_times.append((time.perf_counter() - postprocess_start) * 1000.0)
		loaded_images += 1

	if loaded_images == 0:
		raise RuntimeError("No images could be loaded")

	metrics = evaluate(predictions, ground_truths)
	preprocess_ms = sum(preprocess_times) / len(preprocess_times)
	inference_ms = sum(inference_times) / len(inference_times)
	postprocess_ms = sum(postprocess_times) / len(postprocess_times)
	total_ms = preprocess_ms + inference_ms + postprocess_ms

	return {
		"Model": MODEL_NAME,
		"Format": "Maix/NPU",
		"Quantization": "INT8",
		"Size (MB)": round(artifact_size_mb(model_path), 1),
		"Images": loaded_images,
		"Mean Precision": round(metrics["precision"], 4),
		"Mean Recall": round(metrics["recall"], 4),
		"mAP50": round(metrics["mAP50"], 4),
		"mAP50-95": round(metrics["mAP50-95"], 4),
		"Preprocess time (ms)": round(preprocess_ms, 2),
		"Inference time (ms)": round(inference_ms, 2),
		"Postprocess time (ms)": round(postprocess_ms, 2),
		"FPS": round(1000.0 / total_ms if total_ms > 0 else 0.0, 2),
	}


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Benchmark the YOLO26 model on the validation dataset.")
	parser.add_argument("--model", type=Path, default=MODEL_PATH)
	parser.add_argument("--images", type=Path, default=IMAGE_PATH)
	parser.add_argument("--labels", type=Path, default=LABEL_PATH)
	parser.add_argument("--conf", type=float, default=0.15)
	parser.add_argument("--iou", type=float, default=0.45)
	return parser.parse_args()


def main() -> None:
	args = parse_args()
	print("Loading model and starting benchmark...")
	result = benchmark(
		model_path=args.model.resolve(),
		image_dir=args.images.resolve(),
		label_dir=args.labels.resolve(),
		confidence=args.conf,
		iou_threshold=args.iou,
	)

	headers = list(result)
	row = [result[header] for header in headers]
	print(format_table(headers, row))

	with (ROOT / "benchmarks.log").open("a", encoding="utf-8") as log_file:
		log_file.write(format_table(headers, row) + "\n")


if __name__ == "__main__":
	main()