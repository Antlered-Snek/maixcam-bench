#!/usr/bin/env python3

import argparse
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence
from yaspin import yaspin
from yaspin.spinners import Spinners
from collections import defaultdict



ROOT = Path(__file__).resolve().parent
DATASET_PATH 	= ROOT / "dataset/fasteners-manual-98748372"
IMAGE_PATH 		= DATASET_PATH / "images/val"
LABEL_PATH 		= DATASET_PATH / "labels/val"

# YOLO26
MODEL_NAME 		= "yolo26n-fasteners05"
MODEL_PATH 		= ROOT / "models/yolo26n-fasteners05-480x640/model_13152.mud"

# YOLO11
# MODEL_NAME 		= "yolo11n-fasteners05"
# MODEL_PATH 		= ROOT / "models/yolo11n-fasteners05-480x640/model_13153.mud"


@dataclass(frozen=True)
class GroundTruth:
	image_key: str
	class_id: int
	box: tuple[float, float, float, float]


@dataclass(frozen=True)
class Prediction:
	image_key: str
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


def load_ground_truths(image_key: str, label_path: Path, width: int, height: int) -> list[GroundTruth]:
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
		ground_truths.append(GroundTruth(image_key, class_id, (x1, y1, x2, y2)))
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


def prediction_from_object(image_key: str, obj: object, width: int, height: int) -> Prediction | None:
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

	return Prediction(image_key, int(class_id), float(score), box)


def average_precision(
	predictions: Sequence[Prediction],
	ground_truths: Sequence[GroundTruth],
	class_id: int,
	iou_threshold: float,
) -> tuple[float, float, float]:
	class_preds = sorted(
		(pred for pred in predictions if pred.class_id == class_id),
		key=lambda pred: pred.score,
		reverse=True,
	)
	gts_by_img: dict[str, list[tuple[float, float, float, float]]] = defaultdict(list)
	total_gt = 0
	for gt in ground_truths:
		if gt.class_id == class_id:
			gts_by_img[gt.image_key].append(gt.box)
			total_gt += 1

	if total_gt == 0:
		return 0.0, 0.0, 0.0

	matched = {img_key: [False] * len(boxes) for img_key, boxes in gts_by_img.items()}
	true_positives = []
	false_positives = []

	for pred in class_preds:
		img_gts = gts_by_img.get(pred.image_key)
		if not img_gts:
			true_positives.append(0)
			false_positives.append(1)
			continue

		img_matched = matched[pred.image_key]
		best_index = -1
		best_iou = iou_threshold
		for index, gt_box in enumerate(img_gts):
			if img_matched[index]:
				continue
			iou = box_iou(pred.box, gt_box)
			if iou >= best_iou:
				best_iou = iou
				best_index = index

		if best_index >= 0:
			img_matched[best_index] = True
			true_positives.append(1)
			false_positives.append(0)
		else:
			true_positives.append(0)
			false_positives.append(1)

	cumulative_tp = 0
	cumulative_fp = 0
	recalls = []
	precisions = []
	for is_tp, is_fp in zip(true_positives, false_positives):
		cumulative_tp += is_tp
		cumulative_fp += is_fp
		recalls.append(cumulative_tp / total_gt)
		precisions.append(cumulative_tp / (cumulative_tp + cumulative_fp))

	# 101-point COCO interpolation (monotonic precision envelope).
	mrec = [0.0] + recalls + [1.0]
	mpre = [0.0] + precisions + [0.0]
	for i in range(len(mpre) - 2, -1, -1):
		mpre[i] = max(mpre[i], mpre[i + 1])

	interpolated = 0.0
	for recall_level in (i / 100.0 for i in range(101)):
		interpolated += max(
			(mpre[i] for i in range(len(mrec)) if mrec[i] >= recall_level),
			default=0.0,
		)
	ap = interpolated / 101.0

	precision = cumulative_tp / (cumulative_tp + cumulative_fp) if (cumulative_tp + cumulative_fp) else 0.0
	recall = cumulative_tp / total_gt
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
		class_ap50, precision, recall = average_precision(predictions, ground_truths, class_id, 0.5)
		precisions.append(precision)
		recalls.append(recall)
		ap50.append(class_ap50)

		aps = [class_ap50] + [
			average_precision(predictions, ground_truths, class_id, 0.50 + i * 0.05)[0]
			for i in range(1, 10)
		]
		ap50_95.append(sum(aps) / 10.0)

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

	detector = nn.YOLO26(model=str(model_path), dual_buff=False)
	# detector = nn.YOLO11(model=str(model_path), dual_buff=False)
	image_paths = sorted(
		path
		for path in image_dir.iterdir()
		if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
	)
	if not image_paths:
		raise FileNotFoundError(f"No images found in: {image_dir}")

	predictions: list[Prediction] = []
	ground_truths: list[GroundTruth] = []
	decode_times = []
	preprocess_times = []
	inference_times = []
	postprocess_times = []
	loaded_images = 0
	wall_start = time.perf_counter()

	for image_id, image_path in enumerate(image_paths):
		image_key = image_path.stem
		decode_start = time.perf_counter()
		try:
			img = image.load(str(image_path))
		except Exception as error:
			print(f"Warning: could not load {image_path.name}: {error}")
			continue
		decode_times.append((time.perf_counter() - decode_start) * 1000.0)

		target_w, target_h = 640, 480
		preprocess_start = time.perf_counter()
		orig_w, orig_h = image_size(image, img)
		if (orig_w, orig_h) != (target_w, target_h):
			img_in = img.resize(target_w, target_h, fit=image.Fit.FIT_FILL)
		else:
			img_in = img
		preprocess_times.append((time.perf_counter() - preprocess_start) * 1000.0)

		inference_start = time.perf_counter()
		objects = detector.detect(img_in, conf_th=confidence, iou_th=iou_threshold)
		inference_times.append((time.perf_counter() - inference_start) * 1000.0)

		postprocess_start = time.perf_counter()
		for obj in objects:
			prediction = prediction_from_object(image_key, obj, target_w, target_h)
			if prediction is not None:
				predictions.append(prediction)
		postprocess_times.append((time.perf_counter() - postprocess_start) * 1000.0)

		label_path = label_dir / f"{image_path.stem}.txt"
		ground_truths.extend(load_ground_truths(image_key, label_path, target_w, target_h))
		loaded_images += 1

	wall_elapsed_s = max(time.perf_counter() - wall_start, 1e-9)
	if loaded_images == 0:
		raise RuntimeError("No images could be loaded")

	# print("=== BENCH_DIAG START ===")
	# print(f"counts: preds={len(predictions)} gts={len(ground_truths)} loaded_images={loaded_images}")
	# print(f"classes: pred={sorted({p.class_id for p in predictions})} gt={sorted({g.class_id for g in ground_truths})}")
	# print(f"label_dir={label_dir} exists={label_dir.exists()}")

	# if image_paths:
	# 	p0 = image_paths[0]
	# 	lbl0 = label_dir / f"{p0.stem}.txt"
	# 	print(f"first_img={p0} stem={p0.stem} lbl_exists={lbl0.exists()}")
	# 	if lbl0.exists():
	# 		print("first_lbl_lines:", lbl0.read_text().splitlines()[:5])

	# if "detector" in locals():
	# 	print("detector_attrs:", [a for a in dir(detector) if not a.startswith("__")])
	# 	for fn in ("input_width", "input_height", "input_size", "labels"):
	# 		if hasattr(detector, fn):
	# 			attr = getattr(detector, fn)
	# 			try:
	# 				print(f"detector.{fn}:", attr() if callable(attr) else attr)
	# 			except Exception as e:
	# 				print(f"detector.{fn} err:", e)

	# if "objects" in locals() and objects:
	# 	obj0 = objects[0]
	# 	print("raw_obj0_type:", type(obj0), "dir:", [a for a in dir(obj0) if not a.startswith("__")])
	# 	for k in ("x", "y", "w", "h", "x1", "y1", "x2", "y2", "score", "conf", "class_id", "label", "points"):
	# 		if hasattr(obj0, k):
	# 			print(f"  obj0.{k} =", getattr(obj0, k))

	# gt_by_key = defaultdict(list)
	# pred_by_key = defaultdict(list)
	# for g in ground_truths:
	# 	gt_by_key[g.image_key].append(g)
	# for p in predictions:
	# 	pred_by_key[p.image_key].append(p)

	# shared_keys = sorted(set(gt_by_key) & set(pred_by_key))
	# print(f"unique_pred_keys={len(pred_by_key)} unique_gt_keys={len(gt_by_key)} shared_keys={len(shared_keys)}")
	# print("sample_pred_keys:", list(pred_by_key.keys())[:5])
	# print("sample_gt_keys:", list(gt_by_key.keys())[:5])

	# def _iou(a, b):
	# 	ax1, ay1, ax2, ay2 = a
	# 	bx1, by1, bx2, by2 = b
	# 	ix1, iy1 = max(ax1, bx1), max(ay1, by1)
	# 	ix2, iy2 = min(ax2, bx2), min(ay2, by2)
	# 	iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
	# 	inter = iw * ih
	# 	if inter <= 0.0:
	# 		return 0.0
	# 	area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
	# 	area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
	# 	return inter / max(area_a + area_b - inter, 1e-9)

	# def _xywh_to_xyxy(box):
	# 	x, y, w, h = box
	# 	return (x, y, x + w, y + h)

	# def _cxcywh_to_xyxy(box):
	# 	cx, cy, w, h = box
	# 	return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)

	# def _swap_xy(box):
	# 	x1, y1, x2, y2 = box
	# 	return (y1, x1, y2, x2)

	# variants = {
	# 	"as_is": lambda b: b,
	# 	"xywh_tl": _xywh_to_xyxy,
	# 	"cxcywh": _cxcywh_to_xyxy,
	# 	"swap_xy": _swap_xy,
	# 	"swap_xy_xywh": lambda b: _xywh_to_xyxy(_swap_xy(b)),
	# }

	# for name, fn in variants.items():
	# 	hits50 = 0
	# 	max_i = 0.0
	# 	total_p = 0
	# 	for k in shared_keys:
	# 		gboxes = [g.box for g in gt_by_key[k]]
	# 		for p in pred_by_key[k]:
	# 			total_p += 1
	# 			pb = fn(p.box)
	# 			best = max((_iou(pb, gb) for gb in gboxes), default=0.0)
	# 			if best > max_i:
	# 				max_i = best
	# 			if best >= 0.5:
	# 				hits50 += 1
	# 	print(f"variant[{name:12s}]: max_iou={max_i:.4f} hits@0.5={hits50}/{total_p}")

	# for k in shared_keys[:3]:
	# 	print(f"KEY {k}:")
	# 	print("  preds:", [(p.class_id, round(p.score, 3), tuple(round(v, 1) for v in p.box)) for p in pred_by_key[k][:5]])
	# 	print("  gts:  ", [(g.class_id, tuple(round(v, 1) for v in g.box)) for g in gt_by_key[k][:5]])

	# print("=== BENCH_DIAG END ===")

	# print("\n\n")

	metrics = evaluate(predictions, ground_truths)
	decode_ms = sum(decode_times) / len(decode_times)
	preprocess_ms = sum(preprocess_times) / len(preprocess_times)
	inference_ms = sum(inference_times) / len(inference_times)
	postprocess_ms = sum(postprocess_times) / len(postprocess_times)
	compute_ms = preprocess_ms + inference_ms + postprocess_ms

	return {
		"Model": MODEL_NAME,
		"Format": "AXModel",
		"Quantization": "INT8",
		"Mean Precision": round(metrics["precision"], 4),
		"Mean Recall": round(metrics["recall"], 4),
		"mAP50": round(metrics["mAP50"], 4),
		"mAP50-95": round(metrics["mAP50-95"], 4),
		"Decode time (ms)": round(decode_ms, 2),
		"Preprocess time (ms)": round(preprocess_ms, 2),
		"Inference time (ms)": round(inference_ms, 2),
		"Postprocess time (ms)": round(postprocess_ms, 2),
		"Compute FPS": round(1000.0 / compute_ms if compute_ms > 0 else 0.0, 2),
		"Replay FPS": round(loaded_images / wall_elapsed_s, 2),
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
	print("\n\n")
	print(format_table(headers, row))

	with (ROOT / "benchmarks.log").open("a", encoding="utf-8") as log_file:
		log_file.write(format_table(headers, row) + "\n")


if __name__ == "__main__":
	main()