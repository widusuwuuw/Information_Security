import argparse
import json
import pickle
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def load_pairs(path: Path):
    pairs = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            messages = obj["messages"]
            history = []
            for i, message in enumerate(messages):
                if message["role"] == "user":
                    next_msg = messages[i + 1] if i + 1 < len(messages) else None
                    if not next_msg or next_msg["role"] != "assistant":
                        continue
                    question = message["content"].strip()
                    query = f"{question} {obj['category']}"
                    pairs.append(
                        {
                            "id": obj["id"],
                            "category": obj["category"],
                            "source_name": obj["source_name"],
                            "source_url": obj["source_url"],
                            "question": question,
                            "query": query,
                            "answer": next_msg["content"].strip(),
                        }
                    )
                    history.extend([question, next_msg["content"].strip()])
    return pairs


def evaluate(vectorizer, matrix, pairs):
    questions = [p["query"] for p in pairs]
    q_matrix = vectorizer.transform(questions)
    sims = cosine_similarity(q_matrix, matrix)
    return {"eval_pairs": len(pairs), "avg_top1_similarity": round(float(sims.max(axis=1).mean()), 4) if pairs else 0}


def self_retrieval(vectorizer, matrix, pairs):
    questions = [p["query"] for p in pairs]
    gold_ids = [p["id"] + "::" + p["question"] for p in pairs]
    q_matrix = vectorizer.transform(questions)
    sims = cosine_similarity(q_matrix, matrix)
    top1 = 0
    top3 = 0
    for row_idx, row in enumerate(sims):
        order = row.argsort()[::-1]
        ranked = [pairs[i]["id"] + "::" + pairs[i]["question"] for i in order[:3]]
        if ranked[0] == gold_ids[row_idx]:
            top1 += 1
        if gold_ids[row_idx] in ranked:
            top3 += 1
    return {
        "self_eval_pairs": len(pairs),
        "top1": round(top1 / len(pairs), 4) if pairs else 0,
        "top3": round(top3 / len(pairs), 4) if pairs else 0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, default=Path("data/processed/train.jsonl"))
    parser.add_argument("--valid", type=Path, default=Path("data/processed/valid.jsonl"))
    parser.add_argument("--index", type=Path, default=Path("data/processed/ship_qa_all.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("outputs/retrieval_baseline"))
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    train_pairs = load_pairs(args.train)
    valid_pairs = load_pairs(args.valid)
    index_pairs = load_pairs(args.index)

    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 4),
        min_df=1,
        sublinear_tf=True,
        norm="l2",
    )
    train_matrix = vectorizer.fit_transform([p["query"] for p in train_pairs])
    metrics = evaluate(vectorizer, train_matrix, valid_pairs)
    metrics.update(self_retrieval(vectorizer, train_matrix, train_pairs))
    metrics.update(
        {
            "train_pairs": len(train_pairs),
            "index_pairs": len(index_pairs),
            "model": "char-ngram-tfidf-retrieval",
        }
    )

    index_vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 4),
        min_df=1,
        sublinear_tf=True,
        norm="l2",
    )
    index_matrix = index_vectorizer.fit_transform([p["query"] for p in index_pairs])

    with (args.out / "retrieval_model.pkl").open("wb") as f:
        pickle.dump({"vectorizer": index_vectorizer, "matrix": index_matrix, "pairs": index_pairs}, f)
    (args.out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
