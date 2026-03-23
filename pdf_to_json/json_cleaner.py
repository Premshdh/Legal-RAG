import json
from pathlib import Path

def collect_unique_values(json_data, target_key):
    seen = set()
    result = []

    def extract(obj):
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k == target_key:
                    if v not in seen:
                        seen.add(v)
                        result.append(v)
                else:
                    extract(v)
        elif isinstance(obj, list):
            for item in obj:
                extract(item)

    extract(json_data)
    return result


def merge_union_values(items):
    """Merge list of dicts by combining different values intelligently."""
    if not items:
        return {}
    merged = {}
    keys = set().union(*[item.keys() for item in items])

    for k in keys:
        values = [item.get(k) for item in items if item.get(k) is not None]

        if not values:
            merged[k] = None
        elif all(v == values[0] for v in values):
            merged[k] = values[0]
        elif all(isinstance(v, str) for v in values):
            merged[k] = max(values, key=len)  # pick longest string
        elif all(isinstance(v, list) for v in values):
            merged[k] = list(set(sum(values, [])))  # merge lists
        else:
            merged[k] = values[0]

    return merged


def process_section_value(section_value, json_data, output_file="cleaned.json"):
    collected = []

    def search(obj):
        if isinstance(obj, dict):
            if str(obj.get("section")) == str(section_value):
                collected.append({
                    "chapter_number": obj.get("chapter_number"),
                    "chapter_name": obj.get("chapter_name"),
                    "section_name": obj.get("section_name"),
                    "section": obj.get("section"),
                    "content": obj.get("content"),
                    "illustrations": obj.get("illustrations")
                })
            for v in obj.values():
                search(v)
        elif isinstance(obj, list):
            for item in obj:
                search(item)

    search(json_data)

    if collected:
        merged_data = merge_union_values(collected)

        output_path = Path(output_file)
        if output_path.exists():
            with open(output_path, "r", encoding="utf-8") as f:
                existing = json.load(f)
        else:
            existing = []

        existing.append(merged_data)

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(existing, f, indent=4, ensure_ascii=False)

        print(f"Section '{section_value}' processed and appended to {output_file}")
    else:
        print(f" No matching section found for '{section_value}'")


# ------------------ MAIN RUN ------------------
with open("output.json", "r", encoding="utf-8") as f:
    big_data = json.load(f)

# Step 1: Get all unique section values
unique_sections = collect_unique_values(big_data, "section")

# Step 2: Iterate through each unique section and process it
for section in unique_sections:
    process_section_value(section, big_data)
