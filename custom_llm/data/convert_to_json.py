import json
import os

INPUT_PATH = "/Users/mukeshdas/Desktop/custom_llm/custom_llm/data/raw/scenarios.txt"
OUTPUT_PATH = "/Users/mukeshdas/Desktop/custom_llm/custom_llm/data/processed/train.json"


def parse_line(line: str):
    line = line.strip()
    if not line:
        return None

    parts = line.split(" ACTION_", 1)
    if len(parts) != 2:
        return None

    return {
        "input": parts[0].strip(),
        "output": "ACTION_" + parts[1].strip()
    }


def convert():
    dataset = []

    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        for line in f:
            item = parse_line(line)
            if item:
                dataset.append(item)

    print("Parsed samples:", len(dataset))
    print("Writing to:", OUTPUT_PATH)

    # write safely
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2)
        f.flush()
        os.fsync(f.fileno())

    print("File write completed")

    # verify immediately
    with open(OUTPUT_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
        print("Verified saved samples:", len(data))


if __name__ == "__main__":
    convert()
