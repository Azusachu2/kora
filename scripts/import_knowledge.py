"""把 JSONL 文档导入正在运行的 Kora 知识库（POST /knowledge/add）。

默认导入仓库自带的 41 篇商城客服文档（evaluation/datasets/retrieval_corpus.jsonl），
每行一个 {"title": ..., "content": ...}。按标题识别文档：同名文档会被更新而不是重复写入，
所以可以反复执行；内置的 6 篇默认文档也在其中，导入后不会出现两份。

    python scripts/import_knowledge.py                       # 导入到 http://127.0.0.1:8000
    python scripts/import_knowledge.py --url http://host:8000 --token <管理员 Token>
    python scripts/import_knowledge.py --dry-run             # 只校验文件，不写入

只用标准库，不需要安装项目依赖。启用鉴权（KORA_API_TOKENS）时需要管理员 Token，也可用环境变量 KORA_ADMIN_TOKEN。
"""
import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FILE = ROOT / "evaluation" / "datasets" / "retrieval_corpus.jsonl"


def load(path: Path):
    documents = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        title, content = str(row.get("title", "")).strip(), str(row.get("content", "")).strip()
        if not title or not content:
            raise ValueError(f"{path.name} 第 {number} 行缺少 title 或 content")
        documents.append({"title": title, "content": content})
    titles = [doc["title"] for doc in documents]
    duplicates = sorted({title for title in titles if titles.count(title) > 1})
    if duplicates:
        raise ValueError(f"标题重复，后一篇会覆盖前一篇：{duplicates}")
    return documents


def post(url: str, payload, token: str):
    request = urllib.request.Request(url, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"), method="POST",
                                     headers={"Content-Type": "application/json",
                                              **({"Authorization": f"Bearer {token}"} if token else {})})
    with urllib.request.urlopen(request, timeout=300) as response:
        return json.loads(response.read().decode("utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description="导入 JSONL 文档到 Kora 知识库")
    parser.add_argument("--file", type=Path, default=DEFAULT_FILE)
    parser.add_argument("--url", default=os.getenv("KORA_URL", "http://127.0.0.1:8000"))
    parser.add_argument("--token", default=os.getenv("KORA_ADMIN_TOKEN", ""))
    parser.add_argument("--batch", type=int, default=20)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    documents = load(args.file)
    print(f"读取 {len(documents)} 篇文档：{args.file}")
    if args.dry_run:
        return 0
    endpoint = args.url.rstrip("/") + "/knowledge/add"
    total = None
    try:
        for start in range(0, len(documents), max(1, args.batch)):
            batch = documents[start:start + args.batch]
            result = post(endpoint, {"documents": batch}, args.token)
            total = result.get("total_chunks")
            print(f"  {start + 1}-{start + len(batch)}：写入 {result.get('added_chunks')} 个片段")
    except urllib.error.HTTPError as ex:
        print(f"导入失败：HTTP {ex.code} {ex.read().decode('utf-8', 'replace')[:300]}", file=sys.stderr)
        return 1
    except urllib.error.URLError as ex:
        print(f"连不上 {endpoint}：{ex.reason}", file=sys.stderr)
        return 1
    print(f"完成，知识库现有 {total} 个片段")
    return 0


if __name__ == "__main__":
    sys.exit(main())
