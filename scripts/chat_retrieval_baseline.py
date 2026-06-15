import argparse
import pickle
from pathlib import Path

from sklearn.metrics.pairwise import cosine_similarity


KEYWORD_HINTS = {
    "横摇": "船舶动力学 稳性 耐波性 参数横摇 GM 横摇周期",
    "稳性": "船舶动力学 稳性 GM 复原力矩 横摇",
    "GM": "船舶动力学 稳性 稳心高度 横摇周期",
    "氨燃料": "氨燃料 安全理念 替代燃料 毒性 腐蚀 泄漏 通风 探测报警",
    "密闭空间": "密闭空间安全 进入 救援 通风 气体检测 PPE",
    "PPE": "个人防护 PPE 船厂安全 危害评估",
    "救生艇": "救生艇 救生设备 演习 安全",
}


def expand_query(question: str):
    hints = [hint for keyword, hint in KEYWORD_HINTS.items() if keyword in question]
    return question if not hints else f"{question} {' '.join(hints)}"


def answer(model, question: str, top_k: int = 3):
    vectorizer = model["vectorizer"]
    matrix = model["matrix"]
    pairs = model["pairs"]
    q_matrix = vectorizer.transform([expand_query(question)])
    sims = cosine_similarity(q_matrix, matrix)[0]
    order = sims.argsort()[::-1][:top_k]
    results = []
    for idx in order:
        item = pairs[idx]
        results.append(
            {
                "score": float(sims[idx]),
                "id": item["id"],
                "category": item["category"],
                "question": item["question"],
                "answer": item["answer"],
                "source_name": item["source_name"],
                "source_url": item["source_url"],
            }
        )
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("outputs/retrieval_baseline/retrieval_model.pkl"))
    parser.add_argument("--question", type=str, default="")
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    with args.model.open("rb") as f:
        model = pickle.load(f)

    if args.question:
        queries = [args.question]
    else:
        queries = [
            "船厂密闭空间作业前需要注意什么？",
            "氨燃料船舶有哪些主要安全风险？",
            "船舶横摇为什么会影响安全？",
        ]

    for query in queries:
        print("=" * 80)
        print(f"用户：{query}")
        results = answer(model, query, top_k=args.top_k)
        best = results[0]
        print(f"助手：{best['answer']}")
        print(f"匹配问题：{best['question']}")
        print(f"类别：{best['category']}")
        print(f"来源：{best['source_name']}")
        print(f"相似度：{best['score']:.4f}")
        if args.top_k > 1:
            print("候选：")
            for item in results[1:]:
                print(f"- {item['score']:.4f} {item['id']} {item['question']}")


if __name__ == "__main__":
    main()
