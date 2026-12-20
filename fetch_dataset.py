import asyncio
import hashlib
import json
import random
import shutil
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit
# from yaspin import yaspin
# from yaspin.spinners import Spinners


DATASET_YAML = "./dataset/fasteners-manual.ndjson"
DATASET_OUTPUT = "./dataset"
DOWNLOAD_SPLIT: list[str] = ["val"]  # ["train", "val", "test"]


def get_split_fraction(fraction: float | list[float | int], split: str) -> float | int:
    if isinstance(fraction, list) and split in (splits := ("train", "val", "test")):
        index = splits.index(split)
        fraction = fraction[index] if index < len(fraction) else 1.0
    elif split != "train":
        fraction = 1.0
    fraction = float(fraction) if fraction in {0, 1} else fraction
    if split in {"train", "val"} and fraction == 0:
        raise ValueError(f"{split} fraction must select at least one image")
    return fraction


def _read_url(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=60) as response:
        return response.read()


def _stable_url(url: str) -> str:
    parts = urlsplit(url)
    return urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))


def _download(url: str | Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".part")
    try:
        if isinstance(url, Path):
            shutil.copyfile(url, temporary)
        else:
            with urllib.request.urlopen(url, timeout=60) as response, temporary.open("wb") as file:
                shutil.copyfileobj(response, file)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


async def convert_ndjson_to_yolo(
    ndjson_path: str | Path,
    output_path: str | Path | None = None,
    fraction: float | int | list[float | int] = 1.0,
) -> Path:
    """Convert a detection-style NDJSON dataset into images/, labels/, and data.yaml."""
    source = str(ndjson_path)
    local = Path(source).is_file()
    if local:
        ndjson_path = Path(source)
        text = await asyncio.to_thread(ndjson_path.read_text)
        source_id = str(ndjson_path.resolve())
    else:
        text = (await asyncio.to_thread(_read_url, source)).decode("utf-8")
        source_id = _stable_url(source)
    lines = [json.loads(line) for line in text.splitlines() if line.strip()]
    if not lines:
        raise ValueError(f"NDJSON dataset is empty: {source}")

    metadata, records = lines[0], lines[1:]
    task = metadata.get("task", "detect")
    if task in {"classify", "depth"}:
        raise ValueError(f"Unsupported NDJSON task: {task}")
    valid_splits = {"train", "val", "test"}
    if not DOWNLOAD_SPLIT or any(split not in valid_splits for split in DOWNLOAD_SPLIT):
        raise ValueError(f"DOWNLOAD_SPLIT must contain one or more of {sorted(valid_splits)}")
    download_splits = tuple(dict.fromkeys(DOWNLOAD_SPLIT))
    fraction = (
        [get_split_fraction(fraction, split) for split in ("train", "val", "test")[: len(fraction)]]
        if isinstance(fraction, list)
        else get_split_fraction(fraction, "train")
    )
    local_path = metadata.pop("path", None) if local else None
    stable_records = []
    for index, record in enumerate(records):
        split, original_name = record.get("split"), record.get("file")
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Invalid NDJSON split: {split!r}")
        if not isinstance(original_name, str) or not original_name or original_name != Path(original_name).name:
            raise ValueError(f"Invalid NDJSON image name: {original_name!r}")
        url = record.get("url")
        if local_path:
            url = (ndjson_path.parent / local_path / "images" / split / original_name).resolve()
        if not url:
            raise ValueError(f"Missing image URL for {original_name!r}")
        suffix = Path(original_name).suffix.lstrip(".")
        suffix = suffix if suffix.isalnum() and len(suffix) <= 10 else "jpg"
        stems = (Path(urlsplit(str(url)).path).stem, Path(original_name).stem)
        content_hash = next(
            (stem.lower() for stem in stems if len(stem) == 32 and all(c in "0123456789abcdef" for c in stem)),
            None,
        )
        record["_output_file"] = f"{content_hash or index}_{index}.{suffix}"
        record["_url"] = url
        hash_record = {key: value for key, value in record.items() if not key.startswith("_") and key != "url"}
        hash_record["_source"] = _stable_url(str(url)) if isinstance(url, str) else source_id
        stable_records.append(hash_record)

    splits = {record["split"] for record in records}
    if "train" in download_splits and "train" not in splits:
        raise ValueError(f"Dataset missing required 'train' split. Found splits: {sorted(splits)}")
    if "val" in download_splits and "val" not in splits and "train" in splits:
        train_records = [record for record in records if record["split"] == "train"]
        if len(train_records) < 2:
            raise ValueError("At least two train images are required when the dataset has no val split")
        random.Random(0).shuffle(train_records)
        val_count = max(1, len(train_records) // 10)
        for record in train_records[:val_count]:
            record["split"] = "val"
        splits.add("val")

    class_names = {int(key): str(value) for key, value in metadata.get("class_names", {}).items()}
    class_ids = {
        int(label[0])
        for record in records
        for labels in record.get("annotations", {}).values()
        for label in labels
        if label
    }
    if any(class_id < 0 for class_id in class_ids | set(class_names)):
        raise ValueError("Class IDs must be non-negative")
    if class_ids or class_names:
        for class_id in range(max(class_ids | set(class_names)) + 1):
            class_names.setdefault(class_id, f"class{class_id}")

    selected = []
    for split in ("train", "val", "test"):
        if split not in download_splits:
            continue
        limit = get_split_fraction(fraction, split)
        if limit:
            split_records = sorted((r for r in records if r["split"] == split), key=lambda r: r["file"])
            count = min(limit if type(limit) is int else round(len(split_records) * limit), len(split_records))
            if count:
                indices = [int(i * (len(split_records) - 1) / max(count - 1, 1)) for i in range(count)]
                selected.extend(split_records[index] for index in indices)

    if not selected:
        raise ValueError(f"No images selected for splits: {', '.join(download_splits)}")
    selected_splits = {record["split"] for record in selected}
    dataset_hash = hashlib.sha256(
        (repr((fraction, download_splits)) + json.dumps([metadata, stable_records], sort_keys=True)).encode()
    ).hexdigest()[:8]
    output_path = Path(output_path or "datasets")
    dataset_dir = output_path / f"{Path(source_id).stem}-{dataset_hash}"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    for split in sorted(selected_splits):
        (dataset_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (dataset_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    async def process(record):
        split, filename = record["split"], record["_output_file"]
        image_path = dataset_dir / "images" / split / filename
        label_path = dataset_dir / "labels" / split / f"{Path(filename).stem}.txt"
        annotations = record.get("annotations", {})
        labels = next(iter(annotations.values()), [])
        label_path.write_text("\n".join(" ".join(map(str, item)) for item in labels) + ("\n" if labels else ""))
        if not image_path.is_file():
            await asyncio.to_thread(_download, record["_url"], image_path)

    await asyncio.gather(*(process(record) for record in selected))

    data = [
        f"path: {json.dumps(str(dataset_dir.resolve()))}",
        *(f"{split}: images/{split}" for split in ("train", "val", "test") if split in selected_splits),
        f"nc: {len(class_names)}",
        "names:",
        *(f"  {index}: {json.dumps(name)}" for index, name in sorted(class_names.items())),
    ]
    if task:
        data.insert(1, f"task: {json.dumps(task)}")
    yaml_path = dataset_dir / "data.yaml"
    yaml_path.write_text("\n".join(data) + "\n")
    return yaml_path


# @yaspin(spinner=Spinners.dots, text="Downloading Dataset...", timer=True)
async def main():
    yaml_path = await convert_ndjson_to_yolo(DATASET_YAML, output_path=DATASET_OUTPUT)
    print("Generated YOLO dataset YAML:", yaml_path)


if __name__ == "__main__":
    asyncio.run(main())
