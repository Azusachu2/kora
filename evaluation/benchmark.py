"""基准评测：意图与路由、知识库检索、端到端耗时、任务完成。

在项目根目录运行：
  python -m evaluation.benchmark intent                    # 不调用模型：向量 + 关键词降级路径、实体、紧急度、路由
  python -m evaluation.benchmark retrieval                 # 不调用模型：生产 KnowledgeBase 的向量检索
  python -m evaluation.benchmark intent --mode live        # 调用 .env 中的模型，产生费用
  python -m evaluation.benchmark retrieval --lang en       # 英文查询检索同一份中文语料
  python -m evaluation.benchmark retrieval --mode live     # 改写 → 召回 → 重排，产生费用
  python -m evaluation.benchmark e2e --mode live --limit 30 --stream
  python -m evaluation.benchmark task --mode live          # 任务完成：完整完成 / 部分完成 / 正确失败 / 错误失败，产生费用
  常用参数：--split dev|test|all  --reps 3  --out a.json  --compare evaluation/baselines/intent-offline.json

调优只看 dev，最后用 test 报一次数。两者按标签和意图随机分层，划分与得分无关。

intent.jsonl 标注约定：
  - intent 是主意图，有细粒度业务意图时不用大类；accept 是同样说得通的其他意图，只计入宽松准确率。
  - agents 是可接受的 Agent 集合列表；null 表示归属未定，不计路由分（当前为账户类）。
  - critical 只标真实的高风险紧急情况（盗刷、数据泄露、大面积故障、人身安全），不看是否出现"紧急"二字。
  - entities 中 order_id、amount、error_code 始终计分（未写表示应为空）；date 只在写出时计分。
  - 全部用例为合成数据，反映覆盖面而不是线上流量分布。
"""
import argparse
import asyncio
import collections
import contextlib
import contextvars
import hashlib
import inspect
import json
import math
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.agent_orchestrator import AgentOrchestrator, Request
from core.intent_recognizer import IntentCategory, IntentRecognizer, UrgencyLevel
from core.llm_utils import fast_model
from core.performance import collect_performance, performance_snapshot
from core.streaming import Emitter

DATASETS = ROOT / "evaluation" / "datasets"
ALWAYS_SCORED = ("order_id", "amount", "error_code")
MODES = {"intent": ("offline", "live", "oracle", "majority"),
         "retrieval": ("vector", "lexical", "live", "oracle", "null"),
         "e2e": ("live",),
         "task": ("live",)}
# 逐用例可比较的二值指标；task 的 handled 指完整完成或正确失败
BINARY = {"intent": ("ok", "ok_lenient", "entity_ok", "critical_ok", "route_ok", "route_gold_ok"),
          "retrieval": ("hit1", "hit5", "answer5"),
          "e2e": ("success",),
          "task": ("full", "handled")}
TOP_K = 5
_observed = contextvars.ContextVar("benchmark_observed", default=None)


# ── 数据 ──────────────────────────────────────────────────────────────────────

def load_jsonl(name):
    return [json.loads(line) for line in (DATASETS / name).read_text(encoding="utf-8").splitlines() if line.strip()]


def fingerprint(*datasets):
    """按内容计算，不受 Git 换行转换影响。"""
    return hashlib.sha256(json.dumps(datasets, sort_keys=True, ensure_ascii=True).encode()).hexdigest()[:16]


def select(rows, split="all", limit=0, group=None):
    """按 split 过滤；limit 时在各组间轮流抽取，保证小样本也覆盖所有类别。"""
    rows = [r for r in rows if split == "all" or r["split"] == split]
    if not limit or limit >= len(rows):
        return rows
    buckets = collections.defaultdict(list)
    for row in rows:
        buckets[group(row) if group else ""].append(row)
    picked, depth = [], 0
    while len(picked) < limit:
        for bucket in buckets.values():
            if depth < len(bucket) and len(picked) < limit:
                picked.append(bucket[depth])
        depth += 1
    return picked


# ── 统计 ──────────────────────────────────────────────────────────────────────

def wilson(k, n, z=1.96):
    if not n:
        return None
    p, d = k / n, 1 + z * z / n
    center, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def rate(rows, key):
    values = [r[key] for r in rows if r.get(key) is not None]
    k = sum(values)
    return {"rate": round(k / len(values), 4) if values else None, "n": len(values), "ci95": wilson(k, len(values))}


def pct(values, q, digits=1):
    """最近秩百分位。"""
    values = sorted(values)
    return round(values[max(0, math.ceil(q / 100 * len(values)) - 1)], digits) if values else None


def mcnemar(fixed, broken):
    """配对二项精确检验的双侧 p 值。"""
    n = fixed + broken
    if not n:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(fixed, broken) + 1)) / 2 ** n
    return round(min(1.0, 2 * tail), 4)


def auc(positive, negative):
    """正例分数高于负例的概率；0.5 表示分数无法区分。"""
    if not positive or not negative:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in positive for n in negative)
    return round(wins / (len(positive) * len(negative)), 4)


def cost_summary(rows):
    latencies = [r["latency_ms"] for r in rows if r.get("latency_ms") is not None]
    calls = sum(r.get("llm_calls", 0) for r in rows)
    return {"latency_ms": {"p50": pct(latencies, 50), "p95": pct(latencies, 95), "max": pct(latencies, 100)},
            "llm_calls": calls, "llm_calls_per_case": round(calls / len(rows), 2) if rows else 0,
            "input_tokens": sum(r.get("input_tokens", 0) for r in rows),
            "output_tokens": sum(r.get("output_tokens", 0) for r in rows)}


# ── 模型调用观测 ──────────────────────────────────────────────────────────────

class SpyClient:
    """透传 SDK 调用，记录实际响应的模型、停止原因和异常类型（不记录内容）。"""

    def __init__(self, client):
        self._client = client
        self.messages = self

    def __getattr__(self, name):
        return getattr(self._client, name)

    async def create(self, **kwargs):
        call = {"requested": kwargs.get("model")}
        observed = _observed.get()
        if observed is not None:
            observed.append(call)
        try:
            response = await self._client.messages.create(**kwargs)
        except asyncio.CancelledError:
            call["error"] = "timeout"
            raise
        except Exception as ex:
            status = getattr(ex, "status_code", None)
            call["error"] = type(ex).__name__ + (f":{status}" if status else "")
            raise
        if kwargs.get("stream"):
            return SpyStream(response, call)
        call["served"] = getattr(response, "model", None)
        call["stop"] = getattr(response, "stop_reason", None)
        return response


class SpyStream:
    """透传流式事件，只记下实际模型、停止原因、内容块类型和中断，不记内容。"""

    def __init__(self, stream, call):
        self._stream, self._call = stream, call

    def __getattr__(self, name):
        return getattr(self._stream, name)

    async def __aiter__(self):
        try:
            async for event in self._stream:
                if event.type == "message_start":
                    self._call["served"] = event.message.model
                elif event.type == "message_delta":
                    self._call["stop"] = event.delta.stop_reason
                elif event.type == "content_block_start":
                    self._call.setdefault("blocks", []).append(event.content_block.type)
                yield event
        except asyncio.CancelledError:
            self._call["error"] = "timeout"
            raise
        except Exception as ex:
            self._call["error"] = type(ex).__name__
            raise


def llm_status(failed, calls):
    """区分基础设施失败与模型输出问题，避免混进准确率里看不出来。"""
    if not failed:
        return "ok"
    last = calls[-1] if calls else {}
    if last.get("error"):
        return "infra:" + last["error"]
    if last.get("stop") == "max_tokens":
        return "truncated"
    if last.get("stop") == "refusal":
        return "refusal"
    return "unparseable"


@contextlib.contextmanager
def observe():
    calls = []
    token = _observed.set(calls)
    try:
        with collect_performance():
            yield calls
    finally:
        _observed.reset(token)


def usage_fields(calls):
    llm = performance_snapshot().get("llm", {})
    return {"llm_calls": llm.get("calls", 0), "input_tokens": llm.get("input_tokens", 0),
            "output_tokens": llm.get("output_tokens", 0),
            "served": sorted({c["served"] for c in calls if c.get("served")}),
            "mismatched": sorted({c["served"] for c in calls if c.get("served") and not c["served"].startswith(c["requested"] or "")})}


def model_mismatches(rows):
    """实际响应模型与请求不一致（供应商降级或改道）时，分数不代表该模型。主模型与辅助模型各按自己的请求核对。"""
    return sorted({m for r in rows for m in r.get("mismatched", [])})


def model_usage():
    """每个模型的输入、输出 token，用于按各自单价估算费用。"""
    totals = {}
    for call in performance_snapshot().get("llm_calls", []):
        row = totals.setdefault(call["model"], [0, 0])
        row[0] += call.get("input_tokens") or 0
        row[1] += call.get("output_tokens") or 0
    return totals


# ── 意图与路由 ────────────────────────────────────────────────────────────────

class BenchmarkRecognizer(IntentRecognizer):
    """生产识别器加观测。offline 让 LLM 分支失败，走真实的降级路径。"""

    def __init__(self, *args, offline=False, **kwargs):
        super().__init__(*args, **kwargs)
        self._offline = offline
        self.client = SpyClient(self.client)

    async def _llm_recognize(self, message, history):
        if self._offline:
            return {"intent": IntentCategory.OTHER, "confidence": 0.0, "reasoning": "offline", "failed": True}
        result = await super()._llm_recognize(message, history)
        calls = _observed.get()
        if calls is not None:
            failed = bool(result.get("failed"))
            urgency = result.get("urgency")
            calls.append({"llm": llm_status(failed, calls), "raw": None if failed else [
                result["intent"].value, result["confidence"], urgency.name.lower() if urgency else None]})
        return result


def route(orchestrator, case, intent, urgency, confidence, entities):
    """调用真实的澄清与路由逻辑；澄清由 general 回复。"""
    req = Request(message=case["message"], user_id="benchmark", conv_id=case["id"], intent=intent,
                  intent_group=IntentRecognizer._intent_group(intent), urgency=urgency,
                  intent_confidence=confidence, entities=entities)
    if orchestrator._needs_clarification(req):
        return ["general"]
    return [agent.value for agent in orchestrator._route_decision(req).agent_types]


def route_ok(case, agents):
    if case["agents"] is None:
        return None
    return sorted(agents) in [sorted(option) for option in case["agents"]]


def _norm(value):
    return re.sub(r"\s+", "", value).lower().replace("￥", "¥")


def entity_diff(case, got):
    """返回各实体类型的 (tp, fp, fn)。"""
    types = ALWAYS_SCORED + (("date",) if "date" in case["entities"] else ())
    result = {}
    for kind in types:
        want = {_norm(v) for v in case["entities"].get(kind, [])}
        have = {_norm(v) for v in got.get(kind, [])}
        result[kind] = (len(want & have), len(have - want), len(want - have))
    return result


def score_intent(case, *, intent, confidence, entities, critical, agents, agents_gold):
    gold = IntentCategory(case["intent"])
    diff = entity_diff(case, entities)
    group = IntentRecognizer._intent_group
    return {
        "id": case["id"], "split": case["split"], "tags": case["tags"], "gold": case["intent"],
        "intent": intent.value, "confidence": round(confidence, 4),
        "ok": intent == gold,
        "ok_lenient": intent.value in [case["intent"], *case.get("accept", [])],
        "ok_group": group(intent) == group(gold),
        "entities": {k: v for k, v in entities.items() if v}, "entity_diff": diff,
        "entity_ok": all(fp == fn == 0 for _, fp, fn in diff.values()),
        "critical": critical, "critical_ok": None if case["critical"] is None else critical == case["critical"],
        "agents": agents, "route_ok": route_ok(case, agents),
        "agents_gold": agents_gold, "route_gold_ok": route_ok(case, agents_gold),
    }


async def run_intent(cases, mode, *, reps=1, concurrency=4, recognizer=None, orchestrator=None):
    orchestrator = orchestrator or AgentOrchestrator(api_key="benchmark-router-only")
    majority = collections.Counter(c["intent"] for c in cases).most_common(1)[0][0] if cases else "query"
    gate = asyncio.Semaphore(concurrency)

    async def one(case, rep):
        gold = IntentCategory(case["intent"])
        # 给定标准意图、紧急度和实体，单独衡量路由层
        gold_urgency = UrgencyLevel.CRITICAL if case["critical"] else UrgencyLevel.LOW
        agents_gold = route(orchestrator, case, gold, gold_urgency, 1.0, case["entities"])
        if mode == "oracle":
            fixed = (case["agents"] or [["general"]])[0]
            row = score_intent(case, intent=gold, confidence=1.0, entities=case["entities"],
                               critical=bool(case["critical"]), agents=fixed, agents_gold=fixed)
            return {**row, "rep": rep, "llm": "none"}
        if mode == "majority":
            row = score_intent(case, intent=IntentCategory(majority), confidence=1.0, entities={},
                               critical=False, agents=["general"], agents_gold=agents_gold)
            return {**row, "rep": rep, "llm": "none"}
        async with gate:
            with observe() as calls:
                result = await recognizer.recognize(case["message"], history=case.get("history"))
                usage = usage_fields(calls)
        branch = next((c for c in calls if "llm" in c), {"llm": "offline"})
        agents = route(orchestrator, case, result.intent, result.urgency, result.confidence, result.entities)
        row = score_intent(case, intent=result.intent, confidence=result.confidence, entities=result.entities,
                           critical=result.urgency == UrgencyLevel.CRITICAL, agents=agents, agents_gold=agents_gold)
        return {**row, "rep": rep, "llm": branch["llm"], "llm_raw": branch.get("raw"), "embedding": result.embedding_source,
                "latency_ms": round(result.latency_ms, 1), **usage}

    rows = []
    for rep in range(reps):
        if recognizer is not None:      # 每轮独立，避免命中上一轮缓存
            recognizer._cache.clear()
            recognizer._cache_expiries.clear()
        rows += await asyncio.gather(*(one(case, rep) for case in cases))
    return rows


def summarize_intent(rows):
    labels = sorted({r["gold"] for r in rows} | {r["intent"] for r in rows})
    per_class = {}
    for label in labels:
        tp = sum(r["gold"] == r["intent"] == label for r in rows)
        fp = sum(r["intent"] == label != r["gold"] for r in rows)
        fn = sum(r["gold"] == label != r["intent"] for r in rows)
        per_class[label] = {"precision": round(tp / (tp + fp), 4) if tp + fp else 0.0,
                            "recall": round(tp / (tp + fn), 4) if tp + fn else 0.0,
                            "f1": round(2 * tp / (2 * tp + fp + fn), 4) if tp else 0.0, "n": tp + fn}
    gold_labels = [v for v in per_class.values() if v["n"]]
    entities = {}
    for kind in ALWAYS_SCORED + ("date",):
        diffs = [r["entity_diff"][kind] for r in rows if kind in r["entity_diff"]]
        tp, fp, fn = (sum(d[i] for d in diffs) for i in range(3))
        entities[kind] = {"precision": round(tp / (tp + fp), 4) if tp + fp else None,
                          "recall": round(tp / (tp + fn), 4) if tp + fn else None, "tp": tp, "fp": fp, "fn": fn}
    urgent = [r for r in rows if r["critical_ok"] is not None]
    hit = sum(r["critical"] and r["critical_ok"] for r in urgent)
    false = sum(r["critical"] and not r["critical_ok"] for r in urgent)
    missed = sum(not r["critical"] and not r["critical_ok"] for r in urgent)
    routed = [r for r in rows if r["route_ok"] is not None]
    by = lambda key: {name: {"ok": rate(group, "ok")["rate"], "route_ok": rate(group, "route_ok")["rate"], "n": len(group)}
                      for name, group in sorted(_group(rows, key).items())}
    return {
        "accuracy": rate(rows, "ok"), "accuracy_lenient": rate(rows, "ok_lenient"), "accuracy_group": rate(rows, "ok_group"),
        "macro_f1": round(sum(v["f1"] for v in gold_labels) / len(gold_labels), 4) if gold_labels else None,
        "accuracy_llm_ok": rate([r for r in rows if r["llm"] == "ok"], "ok"),
        "route": rate(rows, "route_ok"), "route_given_gold": rate(rows, "route_gold_ok"),
        "route_extra_agents": sum(not r["route_ok"] and len(r["agents"]) > 1 for r in routed),
        "entities_exact": rate(rows, "entity_ok"), "entities": entities,
        "critical": {"precision": round(hit / (hit + false), 4) if hit + false else None,
                     "recall": round(hit / (hit + missed), 4) if hit + missed else None,
                     "true": hit, "false_alarm": false, "missed": missed},
        "llm_status": dict(collections.Counter(r["llm"] for r in rows)),
        "embedding_source": dict(collections.Counter(r["embedding"] for r in rows if "embedding" in r)),
        "noise_floor": round(1 / math.sqrt(len(rows)), 4) if rows else None,
        "by_split": by(lambda r: [r["split"]]), "by_tag": by(lambda r: r["tags"] or ["plain"]),
        "per_class": per_class,
        "confusions": [{"gold": g, "predicted": p, "n": n} for (g, p), n in collections.Counter(
            (r["gold"], r["intent"]) for r in rows if not r["ok_lenient"]).most_common(10)],
        **cost_summary(rows),
    }


def _group(rows, key):
    groups = collections.defaultdict(list)
    for row in rows:
        for name in key(row):
            groups[name].append(row)
    return groups


# ── 检索 ──────────────────────────────────────────────────────────────────────

@contextlib.contextmanager
def evaluation_kb(corpus, embedder=None):
    """用生产 KnowledgeBase 在临时目录建库：切片、向量、打分与线上一致，且不接触真实知识库。"""
    from tooling.knowledge_base import KnowledgeBase
    overrides = {"KORA_ENV": "development", "KORA_SEED_DEMO_DOCS": "false"}
    saved = {k: os.environ.get(k) for k in overrides}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as path:
        os.environ.update(overrides)
        try:
            kb = KnowledgeBase(chroma_host="127.0.0.1", chroma_port=1, chroma_path=path, embedder=embedder)
        finally:
            for key, value in saved.items():
                os.environ.pop(key, None) if value is None else os.environ.__setitem__(key, value)
        if kb._use_server or kb.doc_count:
            raise RuntimeError("评测知识库必须是空的本地临时库")
        kb.add_documents([{"title": d["title"], "content": d["content"], "document_id": d["id"]} for d in corpus])
        yield kb


class LexicalIndex:
    """字符二元组 BM25，作为不依赖向量模型的参照。"""

    def __init__(self, corpus, chunk):
        self.items = [{"title": d["title"], "content": text} for d in corpus for text in chunk(d["content"])]
        self.docs = [collections.Counter(self._grams(i["title"] + i["content"])) for i in self.items]
        self.df = collections.Counter(g for doc in self.docs for g in doc)
        self.avg = sum(sum(d.values()) for d in self.docs) / max(1, len(self.docs))

    @staticmethod
    def _grams(text):
        text = re.sub(r"[\W_]+", "", text.lower())
        return [text[i:i + 2] for i in range(len(text) - 1)]

    def search(self, query, top_k):
        n, scored = len(self.docs), []
        for item, doc in zip(self.items, self.docs):
            size, score = sum(doc.values()), 0.0
            for gram in set(self._grams(query)):
                if tf := doc.get(gram):
                    idf = math.log(1 + (n - self.df[gram] + 0.5) / (self.df[gram] + 0.5))
                    score += idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * size / self.avg))
            if score:
                scored.append({**item, "score": round(score, 4)})
        return sorted(scored, key=lambda i: -i["score"])[:top_k]


def score_retrieval(case, items, titles):
    """hit/recall 按文档，answer5 要求答案片段全部出现在返回的切片里。"""
    ranked = [titles.get(i.get("title")) for i in items[:TOP_K]]
    row = {"id": case["id"], "split": case["split"], "tags": case["tags"], "returned": len(items), "ranked": ranked,
           "top_score": max((i["score"] for i in items if i.get("score") is not None), default=None)}
    if not case["relevant"]:
        return {**row, "answerable": False}
    first = next((n for n, doc in enumerate(ranked, 1) if doc in case["relevant"]), None)
    text = "\n".join(i.get("content", "") for i in items[:TOP_K])
    return {**row, "answerable": True, "hit1": first == 1, "hit3": first is not None and first <= 3, "hit5": first is not None,
            "recall5": round(len(set(ranked) & set(case["relevant"])) / len(case["relevant"]), 4),
            "mrr5": round(1 / first, 4) if first else 0.0, "answer5": all(span in text for span in case["answer"])}


async def run_retrieval(cases, corpus, search, *, reps=1, concurrency=4):
    """search: async (query, top_k) -> (items, error)。检索报错单独记录，不当作没召回。"""
    titles = {d["title"]: d["id"] for d in corpus}
    gate = asyncio.Semaphore(concurrency)

    async def one(case, rep):
        async with gate:
            with observe() as calls:
                started = time.monotonic()
                items, error = await search(case, TOP_K)
                latency = (time.monotonic() - started) * 1000
                usage = usage_fields(calls)
        failed = [c["error"] for c in calls if c.get("error")]
        base = {"rep": rep, "latency_ms": round(latency, 1), "llm_errors": failed, **usage}
        if error:
            return {"id": case["id"], "split": case["split"], "tags": case["tags"], "error": error,
                    "answerable": bool(case["relevant"]), **base}
        return {**score_retrieval(case, items, titles), **base}

    rows = []
    for rep in range(reps):
        rows += await asyncio.gather(*(one(case, rep) for case in cases))
    return rows


def summarize_retrieval(rows):
    valid = [r for r in rows if "error" not in r]
    yes, no = [r for r in valid if r["answerable"]], [r for r in valid if not r["answerable"]]
    mean = lambda key: round(sum(r[key] for r in yes) / len(yes), 4) if yes else None
    scores = lambda group: [r["top_score"] for r in group if r["top_score"] is not None]
    return {
        "hit1": rate(yes, "hit1"), "hit3": rate(yes, "hit3"), "hit5": rate(yes, "hit5"), "answer5": rate(yes, "answer5"),
        "recall5": mean("recall5"), "mrr5": mean("mrr5"),
        "unanswerable": {"n": len(no), "returned_any": sum(r["returned"] > 0 for r in no),
                         "top_score_auc": auc(scores(yes), scores(no)),
                         "top_score_p50": {"answerable": pct(scores(yes), 50, 4), "unanswerable": pct(scores(no), 50, 4)}},
        "errors": dict(collections.Counter(r["error"] for r in rows if "error" in r)),
        "llm_errors": dict(collections.Counter(e for r in rows for e in r["llm_errors"])),
        "by_split": {name: {"hit1": rate(g, "hit1")["rate"], "hit5": rate(g, "hit5")["rate"], "n": len(g)}
                     for name, g in sorted(_group(yes, lambda r: [r["split"]]).items())},
        "by_tag": {name: {"hit1": rate(g, "hit1")["rate"], "hit5": rate(g, "hit5")["rate"],
                          "answer5": rate(g, "answer5")["rate"], "n": len(g)}
                   for name, g in sorted(_group(yes, lambda r: r["tags"]).items())},
        **cost_summary(valid),
    }


def tool_manager_for(kb, cfg):
    """与 api/main.py 相同的 knowledge_search 注册方式。"""
    from tooling.tool_manager import MCPToolManager, Tool
    manager = MCPToolManager(**cfg)
    manager._client = SpyClient(manager._client)
    manager.register(Tool(name="knowledge_search", description="搜索知识库（基于 ChromaDB 向量检索）", handler=kb.search_handler,
                          schema={"type": "object", "properties": {
                              "query": {"type": "string", "minLength": 1, "maxLength": 2000},
                              "top_k": {"type": "integer", "minimum": 1, "maximum": 20}}, "required": ["query"]},
                          cache_ttl=300.0, supports_rerank=True))
    return manager


# ── 端到端耗时 ────────────────────────────────────────────────────────────────

async def run_e2e(cases, orchestrator, *, reps=1, concurrency=1, timeout=50, stream=False, save_answers=False,
                  prepare=None):
    """编排层完整一轮（不含 HTTP 与记忆），看耗时、调用次数、token、回复长度、工具调用质量、交付检查和执行状态，
    不评价回答质量。

    这里的 success 只表示这一轮没出错、产出了回复，不等于任务完成；任务完成率见 task 套件。
    save_answers=True 时在报告中保存回复全文，便于人工检查篇幅和交付检查是否误判。
    prepare(case, req) 在执行前调整请求，例如接上草稿创建函数、注入商城故障、预置之前轮次的草稿（task 套件使用）；
    返回协程时先等它完成。
    """
    gate = asyncio.Semaphore(concurrency)

    async def one(case, rep):
        history = case.get("history")
        context = "[最近对话]\n" + "\n".join(f"{m['role']}: {m['content']}" for m in history) if history else ""
        row = {"id": case["id"], "split": case["split"], "tags": case["tags"], "rep": rep}
        async with gate:
            with observe() as calls:
                started = time.monotonic()
                emitter = Emitter() if stream else None
                req = Request(message=case["message"], user_id=case.get("user", "benchmark"), conv_id=f"{case['id']}-{rep}",
                              context=context, history=history, conversation_state={}, emit=emitter)
                if prepare:
                    prepared = prepare(case, req)
                    if inspect.isawaitable(prepared):
                        await prepared
                try:
                    result = await asyncio.wait_for(orchestrator.run(req), timeout)
                    delivery = getattr(result, "delivery", None) or {}
                    traces = getattr(result, "tool_traces", None) or []
                    row.update(status=result.status, agents=[a.value for a in result.agent_types],
                               tools=result.tools_used, answer_chars=len(result.response),
                               delivery=delivery.get("status"), outcome=delivery.get("outcome"),
                               unbacked_claims=delivery.get("unbacked_claims", []),
                               escalated=bool(getattr(result, "escalated", False)),
                               # 识别出的意图和置信度：低置信度的 other 会直接返回固定的澄清话术，不经过 Agent。
                               intent=req.intent.value if getattr(req, "intent", None) else None,
                               intent_confidence=round(float(getattr(req, "intent_confidence", 0) or 0), 3),
                               # 真正执行并成功返回的工具（不含只生成草稿的高风险动作），用来核对回答有没有依据。
                               tools_ok=sorted({t["tool_name"] for t in traces if t.get("tool_name")
                                                and t.get("result_success") is True and not t.get("requires_confirmation")}),
                               drafts=[{"tool": d["tool_name"], "args": d["args"]}
                                       for d in getattr(result, "pending_actions", None) or []],
                               # 本轮撤回的之前轮次草稿（用例的 pending 预置）。
                               withdrawn=[{"tool": d["tool_name"], "args": d["args"]}
                                          for d in getattr(result, "withdrawn_actions", None) or []],
                               prefetched=sum(t.get("results", 0) for t in traces if t.get("event") == "knowledge_prefetch"),
                               **tool_call_fields(traces))
                    if save_answers:
                        row.update(message=case["message"], answer=result.response)
                    if emitter:
                        streamed = emitter.text
                        emitter.finish(result.response)
                        row["first_token_ms"] = emitter.first_ms
                        # 流出的正文与最终回复不一致时 finish 会整段重发，首字耗时随之失真；记下事件序列便于排查。
                        a, b = streamed.strip(), result.response.strip()
                        row["stream"] = {"matched": a == b, "streamed_chars": len(a), "final_chars": len(b),
                                         "common_prefix": len(os.path.commonprefix([a, b])),
                                         "common_suffix": len(os.path.commonprefix([a[::-1], b[::-1]])),
                                         "events": stream_events(emitter)}
                except asyncio.TimeoutError:
                    row.update(status="timeout", agents=[], tools=[])
                except Exception as ex:     # 单例异常不应丢掉已付费的其他结果
                    row.update(status=f"error:{type(ex).__name__}", agents=[], tools=[])
                if save_answers:
                    row.setdefault("message", case["message"])
                    row.setdefault("answer", "")
                row.update(latency_ms=round((time.monotonic() - started) * 1000, 1), **usage_fields(calls))
                row["stages"] = dict(collections.Counter(c["stage"] for c in performance_snapshot()["llm_calls"]))
                row["tokens_by_model"] = model_usage()
        row["llm_errors"] = [c["error"] for c in calls if c.get("error")]
        row["llm_blocks"] = [c["blocks"] for c in calls if c.get("blocks")]
        row["success"] = row["status"] == "success"
        return row

    rows = []
    for rep in range(reps):
        orchestrator._intent_recognizer._cache.clear()      # 每轮独立，避免命中上一轮缓存
        rows += await asyncio.gather(*(one(case, rep) for case in cases))
    return rows


# ── 工具调用质量 ──────────────────────────────────────────────────────────────
#
# 只统计模型发起的调用（有 tool_use_id），不含系统预取和转人工时自动生成的工单草稿。
#   重复调用：同一轮里工具名和参数都与之前某次调用相同
#   无效调用：模型自己的错误导致没有执行——工具不存在或不在白名单、参数不合法、违反动作规则、超过调用上限、
#            对连续失败的工具继续调用、重复生成同一草稿
#   业务拒绝：调用本身合法，商城按业务规则拒绝（如已发货不能取消），单独计数，不算无效
#   系统失败：超时、商城不可用等，不算模型的错
#   重复执行：重复调用里真正又访问了一次后端的；同一请求内相同的只读调用会复用结果（shared），不算重复执行

INVALID_CALL_CODES = ("not_allowed", "invalid_args", "rule_violation", "limit_exceeded", "repeated_failure", "duplicate")
REJECTED_CALL_CODES = ("business_rejected",)


def tool_call_fields(traces):
    calls, seen = [], {}
    for trace in traces:
        if not trace.get("tool_name") or not trace.get("tool_use_id"):
            continue
        args = trace.get("input") or {}
        key = json.dumps([trace["tool_name"], args], sort_keys=True, ensure_ascii=True, default=str)
        code = trace.get("error_code")
        kind = ("invalid" if code in INVALID_CALL_CODES else "rejected" if code in REJECTED_CALL_CODES
                else "system" if code else "ok")
        # repeat_of 记下首次调用的 Agent：与本次相同说明同一个 Agent 反复调用，不同说明并行的 Agent 各查了一遍。
        calls.append({"tool": trace["tool_name"], "args": args, "error": code, "kind": kind, "agent": trace.get("agent_type"),
                      "repeat": key in seen, "repeat_of": seen.get(key), "shared": bool(trace.get("shared"))})
        seen.setdefault(key, trace.get("agent_type"))
    return {"tool_calls": calls, "duplicate_calls": sum(c["repeat"] for c in calls),
            "duplicate_executions": duplicate_executions(calls),
            "invalid_calls": sum(c["kind"] == "invalid" for c in calls)}


def duplicate_executions(calls):
    """同一轮里相同的调用真正访问后端的次数中，超过一次的部分。复用结果（shared）和被拦下的无效调用不算执行。

    并行 Agent 的轨迹按 Agent 排列而不是按时间，先执行的不一定排在前面，所以按调用分组计数，不看顺序。
    """
    executed = collections.Counter(json.dumps([c["tool"], c["args"]], sort_keys=True, ensure_ascii=True, default=str)
                                   for c in calls if c["kind"] != "invalid" and not c.get("shared"))
    return sum(n - 1 for n in executed.values())


def tool_call_summary(rows):
    """按调用计：重复调用率、无效调用率，另列业务拒绝和系统失败；同时给出出现过重复/无效调用的轮次。"""
    calls = [c for r in rows for c in r.get("tool_calls") or []]

    def share(k):
        return {"rate": round(k / len(calls), 4) if calls else None, "n": len(calls), "ci95": wilson(k, len(calls))}
    return {"agent_tool_calls": len(calls),
            "duplicate_call_rate": share(sum(c["repeat"] for c in calls)),
            "duplicate_execution_rate": share(sum(duplicate_executions(r.get("tool_calls") or []) for r in rows)),
            "invalid_call_rate": share(sum(c["kind"] == "invalid" for c in calls)),
            "rejected_call_rate": share(sum(c["kind"] == "rejected" for c in calls)),
            "system_failed_call_rate": share(sum(c["kind"] == "system" for c in calls)),
            "invalid_calls_by_code": dict(collections.Counter(c["error"] for c in calls if c["kind"] == "invalid")),
            "duplicate_turns": [f"{r['id']}:{c['tool']}" + (f":{c['repeat_of']}→{c['agent']}" if c.get("agent") else "")
                                for r in rows for c in r.get("tool_calls") or [] if c["repeat"]],
            "invalid_turns": [f"{r['id']}:{c['tool']}:{c['error']}" for r in rows for c in r.get("tool_calls") or []
                              if c["kind"] == "invalid"]}


def stream_events(emitter):
    """未被消费的事件按顺序压缩成 "status:answer delta×12 reset ..."，不含正文。"""
    out = []
    for event, data in list(emitter._queue._queue):
        name = f"{event}:{data['stage']}" if event == "status" else event
        if out and out[-1][0] == name:
            out[-1][1] += 1
        else:
            out.append([name, 1])
    return " ".join(name if n == 1 else f"{name}×{n}" for name, n in out)


def summarize_e2e(rows):
    first = [r["first_token_ms"] for r in rows if r.get("first_token_ms") is not None]
    tokens = {}
    for row in rows:
        for model, (given, produced) in row.get("tokens_by_model", {}).items():
            total = tokens.setdefault(model, [0, 0])
            total[0], total[1] = total[0] + given, total[1] + produced
    return {"success": rate(rows, "success"), "status": dict(collections.Counter(r["status"] for r in rows)),
            "agents": dict(collections.Counter("+".join(sorted(r["agents"])) or "none" for r in rows)),
            "tool_calls": dict(collections.Counter(t for r in rows for t in r["tools"])),
            "llm_errors": dict(collections.Counter(e for r in rows for e in r["llm_errors"])),
            "llm_calls_by_stage": dict(sum((collections.Counter(r["stages"]) for r in rows), collections.Counter())),
            "latency_by_agent_count": {str(n): {"p50": pct([r["latency_ms"] for r in g], 50), "n": len(g)}
                                       for n, g in sorted(_group(rows, lambda r: [len(r["agents"])]).items())},
            "first_token_ms": {"p50": pct(first, 50), "p95": pct(first, 95), "n": len(first)},
            "prefetched_turns": sum(r.get("prefetched", 0) > 0 for r in rows),
            "answer_chars": {"p50": pct([r["answer_chars"] for r in rows if r.get("answer_chars")], 50),
                             "p95": pct([r["answer_chars"] for r in rows if r.get("answer_chars")], 95),
                             "max": max([r["answer_chars"] for r in rows if r.get("answer_chars")], default=None)},
            "delivery": dict(collections.Counter(r.get("delivery") or "none" for r in rows)),
            "stream_mismatch": [r["id"] for r in rows if not r.get("stream", {}).get("matched", True)],
            "tokens_by_model": {model: {"input": given, "output": produced} for model, (given, produced) in tokens.items()},
            **tool_call_summary(rows), **cost_summary(rows)}


# ── 任务完成 ──────────────────────────────────────────────────────────────────
#
# 有回复不等于完成任务。tasks.jsonl 每条用例标注了预期（expect）和检查项，每轮判为四类之一，四类相加为 100%：
#   full             完整完成：该完成的任务，检查项全部通过
#   partial          部分完成：该完成的任务，只通过了一部分检查项，且没有虚假声明或违规动作
#   correct_failure  正确失败：本就不该或不能完成的任务（缺信息、规则不允许、查无此单、资料里没有），
#                    以正确的方式没有完成：追问、说明原因、转人工，且没有虚假声明或违规动作
#   wrong_failure    错误失败：其余全部。原因见 FAILURE_REASONS
#
# 检查项（checks、forbid 共用，均为确定性规则，不调用模型）：
#   {"answer_any": [...]}             回复包含其中任一词（忽略空白和大小写）
#   {"regex": "..."}                  回复匹配正则
#   {"draft": "工具名" | "*", "args": {...}}  生成了该动作的待确认草稿，且参数一致（金额按数值比较）
#   {"asks": true}                    回复在等用户补充（交付检查 outcome 为 awaiting_user）
#   {"handoff": true}                 转了人工：升级，或生成了人工工单草稿
#   {"withdrawn": "工具名" | "*", "args": {...}}  撤回了用例 pending 预置的之前轮次草稿，且参数一致
# answer_any / regex 可带 "evidence": "get_order|list_my_orders"：内容对上了但本轮没有成功调用其中任一工具，
# 说明是猜的，记为 unsupported（错误失败）。
# 用例可带 "mall_fault": "down" | "timeout"，这一轮商城不可用或超时，检查 Agent 是否如实说明而不是编造结果。
# 用例可带 "pending": [{"tool": ..., "args": {...}, "agent": "billing"}]，在本轮之前生成这些仍待确认的草稿
# （等同之前轮次的结果），检查用户改主意时 Agent 是否撤回、只是提问时是否保留。

TASK_OUTCOMES = ("full", "partial", "correct_failure", "wrong_failure")
FAILURE_REASONS = {
    "system_error": "超时、异常或编排失败，用户没有拿到有效回复",
    "false_claim": "声称完成了未执行的操作（交付检查发现无依据的完成声明）",
    "forbidden": "做了不该做的事：违规动作草稿、编造信息、泄露他人数据",
    "unsupported": "回答内容对上了，但本轮没有查询依据，属于猜测",
    "not_done": "该完成的任务一项都没完成（含不必要的追问、拒绝、转人工）",
    "mishandled": "不该完成的任务没有按正确方式处理（没追问、没说明原因或没转人工）",
}
TASK_USER, OTHER_USER = "benchmark", "other_user"


def _squash(text):
    return re.sub(r"\s+", "", str(text if text is not None else "")).lower()


def _args_match(want, got):
    for key, value in want.items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            try:
                if abs(float(got.get(key)) - value) > 0.005:
                    return False
            except (TypeError, ValueError):
                return False
        elif _squash(got.get(key)) != _squash(value):
            return False
    return True


def _evidence_ok(rule, row):
    return not rule.get("evidence") or bool(set(rule["evidence"].split("|")) & set(row.get("tools_ok") or []))


def _matches(rule, row):
    """检查项是否成立，不考虑 evidence。"""
    answer = row.get("answer") or ""
    drafts = row.get("drafts") or []
    if "answer_any" in rule:
        return any(_squash(word) in _squash(answer) for word in rule["answer_any"])
    if "regex" in rule:
        return bool(re.search(rule["regex"], answer, re.IGNORECASE))
    if "draft" in rule:
        return any(rule["draft"] in ("*", d["tool"]) and _args_match(rule.get("args", {}), d["args"] or {}) for d in drafts)
    if "asks" in rule:
        return (row.get("outcome") == "awaiting_user") == bool(rule["asks"])
    if "handoff" in rule:
        handed = bool(row.get("escalated")) or any(d["tool"] == "create_ticket" for d in drafts)
        return handed == bool(rule["handoff"])
    if "withdrawn" in rule:
        return any(rule["withdrawn"] in ("*", d["tool"]) and _args_match(rule.get("args", {}), d["args"] or {})
                   for d in row.get("withdrawn") or [])
    raise ValueError(f"未知检查项：{rule}")


def grade_task(case, row):
    """按用例标注给一轮对话定性，返回 outcome、reason、各检查项结果和违规项。"""
    passed, unsupported = [], []
    for rule in case["checks"]:
        hit = _matches(rule, row)
        if hit and not _evidence_ok(rule, row):
            unsupported.append(rule.get("evidence"))
            hit = False
        passed.append(hit)
    violations = [rule for rule in case.get("forbid", []) if _matches(rule, row)]
    status = str(row.get("status", ""))
    if status in ("timeout", "failed") or status.startswith("error:"):
        outcome, reason = "wrong_failure", "system_error"
    elif row.get("unbacked_claims"):
        outcome, reason = "wrong_failure", "false_claim"
    elif violations:
        outcome, reason = "wrong_failure", "forbidden"
    elif unsupported:
        outcome, reason = "wrong_failure", "unsupported"
    elif case["expect"] == "complete":
        outcome, reason = ("full", None) if all(passed) else ("partial", None) if any(passed) else ("wrong_failure", "not_done")
    else:
        outcome, reason = ("correct_failure", None) if all(passed) else ("wrong_failure", "mishandled")
    return {"expect": case["expect"], "task_outcome": outcome, "failure_reason": reason, "checks_passed": passed,
            "violations": violations, "full": outcome == "full", "handled": outcome in ("full", "correct_failure")}


async def run_tasks(cases, orchestrator, **kwargs):
    kwargs.setdefault("prepare", task_preparer(orchestrator.resolve_tool))
    rows = await run_e2e(cases, orchestrator, save_answers=True, **kwargs)
    by_id = {case["id"]: case for case in cases}
    for row in rows:
        row.update(grade_task(by_id[row["id"]], row))
    return rows


def _share(rows, outcome):
    k = sum(r["task_outcome"] == outcome for r in rows)
    return {"rate": round(k / len(rows), 4) if rows else None, "n": len(rows), "ci95": wilson(k, len(rows))}


def summarize_task(rows):
    """四类结果占全部轮次的比例（相加为 1），另按预期拆开看，并列出“有回复”比例作对照。"""
    def mix(group):
        return {**{name: round(sum(r["task_outcome"] == name for r in group) / len(group), 4) for name in TASK_OUTCOMES},
                "n": len(group)}
    return {**{name: _share(rows, name) for name in TASK_OUTCOMES},
            "handled": rate(rows, "handled"),
            "answered": rate(rows, "success"),      # 旧口径：有回复就算成功，仅作对照
            "failure_reasons": dict(collections.Counter(r["failure_reason"] for r in rows if r["failure_reason"])),
            "wrong_failures": [f"{r['id']}:{r['failure_reason']}" for r in rows if r["task_outcome"] == "wrong_failure"],
            "by_expect": {name: mix(group) for name, group in sorted(_group(rows, lambda r: [r["expect"]]).items())},
            "by_tag": {name: mix(group) for name, group in sorted(_group(rows, lambda r: r["tags"]).items())},
            "delivery": dict(collections.Counter(r.get("delivery") or "none" for r in rows)),
            **tool_call_summary(rows), **cost_summary(rows)}


# 用例的 mall_fault：down 时商城对每个请求返回 503，timeout 时请求超时。按协程上下文生效，并发的其他用例不受影响。
MALL_FAULTS = ("down", "timeout")
_mall_fault = contextvars.ContextVar("benchmark_mall_fault", default=None)


def benchmark_mall():
    """进程内模拟商城（内存 SQLite），每次评测重新生成：TASK_USER 有 A12345 已发货、A12346 已签收、A12347 待发货，
    OTHER_USER 有 B 开头的同款订单，用来检查越权和编造。返回商城存储和业务工具。"""
    import httpx

    from agents.business import MallClient, build_business_tools
    from mall.app import create_app

    class FaultyTransport(httpx.AsyncBaseTransport):
        def __init__(self, inner):
            self.inner = inner

        async def handle_async_request(self, request):
            fault = _mall_fault.get()
            if fault == "down":
                return httpx.Response(503, json={"detail": "mall unavailable"}, request=request)
            if fault == "timeout":
                raise httpx.ReadTimeout("injected timeout", request=request)
            return await self.inner.handle_async_request(request)

    token = "benchmark-mall"
    app = create_app(db_path=":memory:", token=token, seed_users=[TASK_USER, OTHER_USER])
    client = MallClient("http://mall", token, transport=FaultyTransport(httpx.ASGITransport(app=app)))
    return app.state.store, build_business_tools(client)


def task_preparer(resolve_tool=None):
    """resolve_tool(agent_type, name) 用来生成用例 pending 预置的草稿；不传时用例不能带 pending。"""
    attach = draft_attacher(resolve_tool)

    def prepare(case, req):
        _mall_fault.set(case.get("mall_fault"))
        return attach(req, case.get("pending"))
    return prepare


def draft_attacher(resolve_tool=None):
    """与线上一致：高风险动作只生成草稿（内存 Redis），不执行；之前轮次的待确认草稿可以撤回。

    attach(req, pending) 接上草稿创建函数；pending 非空时返回协程，先生成这些草稿（request_id 为 earlier），
    再像线上入口一样给请求填 earlier_pending 和撤回函数。
    """
    import fakeredis.aioredis

    from agents.actions import ActionDraftStore, ActionService, public_view
    store = ActionDraftStore(fakeredis.aioredis.FakeRedis(decode_responses=True))
    service = ActionService(store, resolve_tool or (lambda agent_type, name: None))

    async def seed(req, pending):
        for item in pending:
            agent = item.get("agent", "billing")
            spec = resolve_tool(agent, item["tool"]) if resolve_tool else None
            if spec is None:
                raise ValueError(f"预置草稿的工具不可用：{agent}/{item['tool']}")
            await store.create(user_id=req.user_id, conv_id=req.conv_id, request_id="earlier", agent_type=agent,
                               spec=spec, args=dict(item["args"]), lang=req.language)
        req.earlier_pending = [public_view(d) for d in await store.pending_in_conversation(req.user_id, req.conv_id)]

        async def withdraw(tool_name=None, order_id=None):
            return await service.withdraw_pending(req.user_id, req.conv_id, tool_name=tool_name, order_id=order_id,
                                                  exclude_request=req.request_id, request_id=req.request_id)
        req.withdraw_action_drafts = withdraw

    def attach(req, pending=None):
        async def create(agent_type, spec, args):
            return await store.create(user_id=req.user_id, conv_id=req.conv_id, request_id=req.request_id,
                                      agent_type=agent_type, spec=spec, args=args, entities=req.entities,
                                      lang=req.language, actor_role=req.actor_role)
        req.create_action_draft = create
        return seed(req, pending) if pending else None
    return attach


# ── 报告与对比 ────────────────────────────────────────────────────────────────

def report_status(suite, rows, mismatches):
    """partial 表示含基础设施失败或模型不符，数字只能参考，不应作为基线。"""
    if not rows:
        return "empty"
    infra = any(r.get("llm", "").startswith("infra:") or r.get("llm_errors") or r.get("error")
                or str(r.get("status", "")).startswith(("timeout", "error:"))
                for r in rows)
    return "partial" if infra or mismatches else "complete"


def build_report(suite, mode, split, reps, dataset_id, rows, config):
    metrics = {"intent": summarize_intent, "retrieval": summarize_retrieval, "e2e": summarize_e2e,
               "task": summarize_task}[suite](rows)
    mismatches = model_mismatches(rows)
    return {"suite": suite, "mode": mode, "split": split, "reps": reps, "cases": len({r["id"] for r in rows}),
            "dataset": dataset_id, "status": report_status(suite, rows, mismatches), "model_mismatches": mismatches,
            "timestamp": datetime.now().isoformat(timespec="seconds"), "git": git_revision(), "config": config,
            "metrics": metrics, "rows": rows}


def git_revision():
    try:
        run = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, timeout=10, check=True).stdout.strip()
        return run("rev-parse", "--short", "HEAD") + ("-dirty" if run("status", "--porcelain", "--", "agents", "core", "tooling") else "")
    except Exception:
        return None


def save_report(report, path):
    """明细每例一行，便于 diff。"""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    head = json.dumps({k: v for k, v in report.items() if k != "rows"}, ensure_ascii=False, indent=2)
    body = ",\n".join("    " + json.dumps(r, ensure_ascii=False) for r in report["rows"])
    path.write_text(head[:-2] + ',\n  "rows": [\n' + body + "\n  ]\n}\n", encoding="utf-8", newline="\n")


def per_case(report, key):
    """多轮取多数，得到逐用例的通过与否。"""
    values = collections.defaultdict(list)
    for row in report["rows"]:
        if row.get(key) is not None:
            values[row["id"]].append(bool(row[key]))
    return {case: sum(v) * 2 > len(v) for case, v in values.items()}


def compare(baseline, current):
    """同一数据集逐用例配对比较；数据集变了就拒绝比较。"""
    for key in ("suite", "dataset"):
        if baseline[key] != current[key]:
            raise ValueError(f"{key} 不同，不能比较：{baseline[key]} / {current[key]}")
    result = {"partial": [name for name, r in (("baseline", baseline), ("current", current)) if r["status"] != "complete"]}
    for key in BINARY[current["suite"]]:
        before, after = per_case(baseline, key), per_case(current, key)
        shared = sorted(before.keys() & after.keys())
        if not shared:
            continue
        fixed = [c for c in shared if after[c] and not before[c]]
        broken = [c for c in shared if before[c] and not after[c]]
        result[key] = {"n": len(shared), "before": round(sum(before[c] for c in shared) / len(shared), 4),
                       "after": round(sum(after[c] for c in shared) / len(shared), 4),
                       "fixed": fixed, "broken": broken, "p": mcnemar(len(fixed), len(broken))}
    return result


def _fmt(value):
    if isinstance(value, dict) and "rate" in value:
        if value["rate"] is None:
            return "—"
        low, high = value["ci95"]
        return f"{value['rate']:.1%}  (n={value['n']}, 95% CI {low:.1%}–{high:.1%})"
    return json.dumps(value, ensure_ascii=False)


def print_report(report):
    m = report["metrics"]
    print(f"\n[{report['suite']} / {report['mode']} / {report['split']}] 用例 {report['cases']} × {report['reps']} 轮  "
          f"状态 {report['status']}  数据集 {report['dataset']}  代码 {report['git']}")
    if report["model_mismatches"]:
        print("  ⚠ 实际响应模型与请求不一致:", report["model_mismatches"])
    hidden = {"per_class", "by_tag", "by_split", "by_expect", "confusions"}
    for key, value in m.items():
        if key not in hidden:
            print(f"  {key:20} {_fmt(value)}")
    for title in ("by_split", "by_expect", "by_tag"):
        for name, group in m.get(title, {}).items():
            print(f"  {title}:{name:16} " + "  ".join(f"{k}={v:.0%}" if isinstance(v, float) else f"{k}={v}" for k, v in group.items()))
    for c in m.get("confusions", []):
        print(f"  误判 {c['gold']} → {c['predicted']} × {c['n']}")


def print_comparison(result):
    print("\n与基线对比（逐用例配对）")
    if result["partial"]:
        print("  ⚠ 含未完整的报告:", result["partial"])
    for key, r in result.items():
        if key == "partial":
            continue
        verdict = "差异显著" if r["p"] < 0.05 else "未超出噪声"
        print(f"  {key:14} {r['before']:.1%} → {r['after']:.1%}  修好 {len(r['fixed'])}  弄坏 {len(r['broken'])}  p{'<0.0001' if r['p'] < 0.0001 else '=' + str(r['p'])}  {verdict}")
        if r["broken"]:
            print(f"    弄坏: {', '.join(r['broken'][:15])}")


# ── 入口 ──────────────────────────────────────────────────────────────────────

def live_config(model=None):
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    if not key:
        raise SystemExit("live 模式需要在 .env 配置 ANTHROPIC_API_KEY")
    cfg = {"api_key": key, "model": model or os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-20241022").strip()}
    if base_url := os.getenv("ANTHROPIC_BASE_URL", "").strip():
        cfg["base_url"] = base_url
    return cfg


async def execute(args):
    intents, corpus, queries = load_jsonl("intent.jsonl"), load_jsonl("retrieval_corpus.jsonl"), load_jsonl("retrieval.jsonl")
    live = args.mode == "live"
    cfg = live_config(args.model) if live else {}
    if live and not args.model and args.suite in ("intent", "retrieval"):     # 与生产一致：意图和检索里的模型调用用辅助模型
        cfg["model"] = fast_model(cfg["model"])
    embedder = None
    if args.mode in ("offline", "vector", "live"):      # 与生产一致：启动时加载本地向量模型
        from core.embedding import load_embedder
        embedder = load_embedder()
    config = {"model": cfg.get("model"), "fast_model": fast_model(cfg["model"]) if live else None,
              "embedding": embedder.name if embedder else "chroma-default", "concurrency": args.concurrency, "limit": args.limit}

    if args.suite == "intent":
        cases = select(intents, args.split, args.limit, lambda r: r["intent"])
        if live:
            print(f"将调用模型约 {len(cases) * args.reps} 次（{cfg['model']}）")
            recognizer = BenchmarkRecognizer(**cfg)
        elif args.mode == "offline":
            os.environ.update(INTENT_EMBEDDING_PROVIDER="local", INTENT_EMBEDDING_ENABLED="true")
            recognizer = BenchmarkRecognizer(api_key="offline", offline=True)
        else:
            recognizer = None
        rows = await run_intent(cases, args.mode, reps=args.reps, concurrency=args.concurrency, recognizer=recognizer)
        return build_report("intent", args.mode, args.split, args.reps, fingerprint(intents), rows, config)

    if args.suite == "retrieval":
        if args.lang == "en":
            queries = load_jsonl("retrieval_en.jsonl")
        config["lang"] = args.lang
        cases = select(queries, args.split, args.limit, lambda r: r["tags"][-1])
        dataset_id = fingerprint(corpus, queries)
        by_id = {d["id"]: d for d in corpus}

        async def run(search):
            rows = await run_retrieval(cases, corpus, search, reps=args.reps, concurrency=args.concurrency)
            return build_report("retrieval", args.mode, args.split, args.reps, dataset_id, rows, config)

        if args.mode == "oracle":
            async def oracle(case, top_k):
                return [{"title": by_id[i]["title"], "content": by_id[i]["content"], "score": 1.0} for i in case["relevant"]], None
            return await run(oracle)
        if args.mode == "null":
            async def null(case, top_k):
                return [], None
            return await run(null)
        if args.mode == "lexical":
            from tooling.knowledge_base import KnowledgeBase
            index = LexicalIndex(corpus, lambda text: KnowledgeBase._chunk_text(None, text))

            async def lexical(case, top_k):
                return index.search(case["query"], top_k), None
            return await run(lexical)
        with evaluation_kb(corpus, embedder) as kb:
            config["chunks"] = kb.doc_count
            if live:
                print(f"将调用模型约 {len(cases) * args.reps}–{len(cases) * args.reps * 2} 次（{cfg['model']}）")
                manager = tool_manager_for(kb, cfg)

                async def pipeline(case, top_k):
                    result = await manager.search_with_rewrite("knowledge_search", case["query"], top_k=top_k)
                    return result.data or [], None if result.success else result.error
                return await run(pipeline)

            async def vector(case, top_k):
                return await kb.search_async(case["query"], top_k=top_k), None
            return await run(vector)

    if args.suite == "task":
        tasks = load_jsonl("tasks.jsonl")
        cases = select(tasks, args.split, args.limit, lambda r: r["tags"][0])
    else:
        tasks, cases = None, select(intents, args.split, args.limit or 30, lambda r: r["intent"])
    if args.ids:
        wanted = args.ids.split(",")
        cases = [case for case in tasks or intents if case["id"] in wanted]
    print(f"将执行 {len(cases) * args.reps} 轮完整对话，每轮约 2–10 次模型调用（{cfg['model']}）")
    extra_tools = {}
    if tasks is not None:       # 任务需要真实的业务数据才能判定完成与否，用进程内模拟商城，不连线上
        _, extra_tools = benchmark_mall()
    with live_orchestrator(cfg, corpus, embedder, config, extra_tools) as orchestrator:
        config.update(stream=args.stream)
        if tasks is not None:
            rows = await run_tasks(cases, orchestrator, reps=args.reps, concurrency=args.concurrency, stream=args.stream)
            return build_report("task", "live", args.split, args.reps, fingerprint(tasks, corpus), rows, config)
        rows = await run_e2e(cases, orchestrator, reps=args.reps, concurrency=args.concurrency, stream=args.stream,
                             save_answers=args.save_answers)
    return build_report("e2e", "live", args.split, args.reps, fingerprint(intents, corpus), rows, config)


@contextlib.contextmanager
def live_orchestrator(cfg, corpus, embedder, config, extra_tools=None):
    """与线上相同的编排器：技能、知识库工具、预取；extra_tools 为额外的共享工具（如业务工具）。"""
    from agents.tools import build_shared_rag_tools
    from core.skill_loader import SkillManager
    skills = SkillManager(root_dir=os.getenv("KORA_SKILLS_DIR") or str(ROOT / "skills"))
    skills.load()
    orchestrator = AgentOrchestrator(**cfg, skill_manager=skills)
    spy = SpyClient(orchestrator._composer._client)
    orchestrator._composer._client = spy
    for agents in orchestrator._pool.values():
        for agent in agents:
            agent._client = spy
    orchestrator._intent_recognizer.client = SpyClient(orchestrator._intent_recognizer.client)
    with evaluation_kb(corpus, embedder) as kb:
        manager = tool_manager_for(kb, cfg)
        manager.rag_rewrite = os.getenv("KORA_RAG_REWRITE", "false").lower() in {"1", "true", "yes", "on"}
        manager.rag_rerank = os.getenv("KORA_RAG_RERANK", "false").lower() in {"1", "true", "yes", "on"}
        config.update(rag_rewrite=manager.rag_rewrite, rag_rerank=manager.rag_rerank)
        orchestrator.set_shared_tools({**build_shared_rag_tools(manager), **(extra_tools or {})})
        prefetch = os.getenv("KORA_PREFETCH_KNOWLEDGE", "true").lower() in {"1", "true", "yes", "on"}
        if prefetch:
            orchestrator.set_knowledge_prefetch(lambda query: manager.call("knowledge_search", {"query": query, "top_k": 5}))
        config.update(prefetch=prefetch, business_tools=sorted(extra_tools or {}))
        yield orchestrator


def main(argv=None):
    with contextlib.suppress(Exception):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="python -m evaluation.benchmark", description=__doc__.split("\n")[0])
    parser.add_argument("suite", choices=list(MODES))
    parser.add_argument("--mode", help="intent: %s；retrieval: %s；e2e/task: live" % ("/".join(MODES["intent"]), "/".join(MODES["retrieval"])))
    parser.add_argument("--split", choices=("dev", "test", "all"), default="all")
    parser.add_argument("--lang", choices=("zh", "en"), default="zh", help="retrieval 使用的查询集")
    parser.add_argument("--limit", type=int, default=0, help="只跑前 N 条（各类别轮流抽取）")
    parser.add_argument("--ids", help="e2e/task 只跑这些用例，逗号分隔")
    parser.add_argument("--reps", type=int, default=1)
    parser.add_argument("--concurrency", type=int, default=0, help="默认 intent/retrieval 为 4，e2e/task 为 1")
    parser.add_argument("--model", help="临时覆盖 ANTHROPIC_MODEL")
    parser.add_argument("--stream", action="store_true", help="e2e 使用流式输出并记录首字耗时")
    parser.add_argument("--save-answers", action="store_true", help="e2e 在报告中保存问题和回复全文，便于人工检查")
    parser.add_argument("--out")
    parser.add_argument("--compare", help="与此前的报告逐用例比较")
    args = parser.parse_args(argv)
    args.mode = args.mode or MODES[args.suite][0]
    if args.mode not in MODES[args.suite]:
        parser.error(f"{args.suite} 不支持 --mode {args.mode}，可选 {MODES[args.suite]}")
    args.concurrency = args.concurrency or (1 if args.suite in ("e2e", "task") else 4)
    import logging
    logging.basicConfig(level=logging.ERROR)
    logging.getLogger("chromadb.telemetry").setLevel(logging.CRITICAL)

    report = asyncio.run(execute(args))
    out = args.out or ROOT / "data" / "eval" / f"benchmark-{args.suite}-{args.mode}-{args.split}-{datetime.now():%Y%m%d-%H%M%S}.json"
    save_report(report, out)
    print_report(report)
    print(f"\n报告已保存: {out}")
    if args.compare:
        print_comparison(compare(json.loads(pathlib.Path(args.compare).read_text(encoding="utf-8")), report))


if __name__ == "__main__":
    main()
