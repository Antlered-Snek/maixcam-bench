import asyncio
from ultralytics.data.converter import convert_ndjson_to_yolo


DATASET_YAML		= "./dataset/fasteners-manual.ndjson"
DATASET_OUTPUT		= "./dataset"


async def main():
	yaml_path = await convert_ndjson_to_yolo(DATASET_YAML, output_path=DATASET_OUTPUT)
	print("Generated YOLO dataset YAML:", yaml_path)


if __name__ == "__main__":
	asyncio.run(main())