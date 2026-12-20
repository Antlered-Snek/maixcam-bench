import asyncio

from ultralytics.data.converter import convert_ndjson_to_yolo


async def main():
    yaml_path = await convert_ndjson_to_yolo(
        "./dataset/fasteners-manual.ndjson",
        output_path="./dataset",
    )
    print("Generated YOLO dataset YAML:", yaml_path)


if __name__ == "__main__":
    asyncio.run(main())