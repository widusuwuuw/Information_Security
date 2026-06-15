import argparse
import json
import random
from collections import Counter
from pathlib import Path


SOURCE_DIRS = ["1-25", "26-50", "51-75", "76-100"]
SYSTEM_PROMPT = "你是一个面向造船与船厂安全场景的中文问答助手，回答应准确、简洁，并优先给出安全操作建议。"


def iter_jsonl(root: Path):
    for dirname in SOURCE_DIRS:
        for path in sorted((root / dirname).glob("ship_qa_*.jsonl")):
            with path.open("r", encoding="utf-8") as f:
                for line_no, line in enumerate(f, start=1):
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    obj["_file"] = str(path.relative_to(root))
                    obj["_line"] = line_no
                    yield obj


def validate_record(obj: dict):
    required = ["id", "category", "source_name", "source_url", "messages"]
    for key in required:
        if key not in obj or obj[key] in ("", None):
            raise ValueError(f"{obj.get('id', '<missing id>')} missing field: {key}")

    messages = obj["messages"]
    if not isinstance(messages, list) or len(messages) < 5:
        raise ValueError(f"{obj['id']} should contain system + at least two QA turns")
    roles = [m.get("role") for m in messages]
    if roles[0] != "system":
        raise ValueError(f"{obj['id']} first message should be system")
    if roles[1:] != ["user", "assistant"] * ((len(roles) - 1) // 2):
        raise ValueError(f"{obj['id']} has invalid role order: {roles}")
    for message in messages:
        if not message.get("content", "").strip():
            raise ValueError(f"{obj['id']} has empty message content")


def to_hf_chat(obj: dict):
    return {
        "id": obj["id"],
        "category": obj["category"],
        "source_name": obj["source_name"],
        "source_url": obj["source_url"],
        "messages": obj["messages"],
    }


def to_gpt2_dialog_text(obj: dict):
    parts = []
    for message in obj["messages"]:
        role = message["role"]
        content = message["content"].strip()
        if role == "system":
            parts.append(f"[系统]{content}")
        elif role == "user":
            parts.append(f"[用户]{content}")
        elif role == "assistant":
            parts.append(f"[助手]{content}")
    return "".join(parts)


def write_jsonl(path: Path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, default=Path("data/processed"))
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--valid-ratio", type=float, default=0.1)
    args = parser.parse_args()

    root = args.root.resolve()
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    records = []
    ids = set()
    for obj in iter_jsonl(root):
        validate_record(obj)
        if obj["id"] in ids:
            raise ValueError(f"duplicate id: {obj['id']}")
        ids.add(obj["id"])
        records.append(to_hf_chat(obj))

    random.Random(args.seed).shuffle(records)
    n_total = len(records)
    n_train = int(n_total * args.train_ratio)
    n_valid = int(n_total * args.valid_ratio)
    train = records[:n_train]
    valid = records[n_train : n_train + n_valid]
    test = records[n_train + n_valid :]

    write_jsonl(out_dir / "ship_qa_all.jsonl", records)
    write_jsonl(out_dir / "train.jsonl", train)
    write_jsonl(out_dir / "valid.jsonl", valid)
    write_jsonl(out_dir / "test.jsonl", test)
    write_jsonl(out_dir / "train_gpt2_dialog.jsonl", [{"text": to_gpt2_dialog_text(x)} for x in train])
    write_jsonl(out_dir / "valid_gpt2_dialog.jsonl", [{"text": to_gpt2_dialog_text(x)} for x in valid])

    doc_ids = []
    categories = []
    for row in records:
        doc_ids.append(int(row["id"].split("_")[2]))
        categories.append(row["category"].split("-")[0])

    stats = {
        "total": n_total,
        "train": len(train),
        "valid": len(valid),
        "test": len(test),
        "source_dirs": SOURCE_DIRS,
        "doc_id_min": min(doc_ids),
        "doc_id_max": max(doc_ids),
        "system_prompt": SYSTEM_PROMPT,
        "turn_distribution": dict(Counter(sum(1 for m in r["messages"] if m["role"] == "user") for r in records)),
        "top_categories": Counter(categories).most_common(20),
    }
    (out_dir / "dataset_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
