import asyncio
import json
import os
import re
import sys
import types
from collections import Counter
from types import SimpleNamespace

import pytest

try:
    import chromadb
except ModuleNotFoundError:
    sys.modules['chromadb'] = types.ModuleType('chromadb')

from core.intent_recognizer import _TEMPLATES, IntentCategory
from evaluation import benchmark as bench
from evaluation.evaluator import DEFAULT_INTENT_CASES

INTENTS = bench.load_jsonl('intent.jsonl')
CORPUS = bench.load_jsonl('retrieval_corpus.jsonl')
QUERIES = bench.load_jsonl('retrieval.jsonl')
LABELS = {c.value for c in IntentCategory}
AGENTS = {'general', 'technical', 'billing', 'escalation'}


def grams(text):
    text = re.sub(r'[\W_]+', '', text.lower())
    return {text[i:i + 2] for i in range(len(text) - 1)} or {text}


# ── 数据集 ────────────────────────────────────────────────────────────────────

def test_intent_cases_follow_schema_and_cover_every_label_in_both_splits():
    assert len({c['id'] for c in INTENTS}) == len(INTENTS) >= 150
    assert len({(c['message'], json.dumps(c.get('history'))) for c in INTENTS}) == len(INTENTS)
    for case in INTENTS:
        assert case['intent'] in LABELS and set(case.get('accept', [])) <= LABELS - {case['intent']}, case['id']
        assert case['critical'] in (True, False, None) and case['split'] in ('dev', 'test'), case['id']
        assert set(case['entities']) <= {'order_id', 'amount', 'error_code', 'date'}, case['id']
        for option in case['agents'] or []:
            assert option and set(option) <= AGENTS, case['id']
        for values in case['entities'].values():
            assert all(v in case['message'] for v in values), case['id']
        if case['critical'] is True:
            assert case['agents'] == [['escalation']], case['id']
    for split in ('dev', 'test'):
        assert {c['intent'] for c in INTENTS if c['split'] == split} == LABELS


def test_intent_cases_do_not_leak_from_prompt_templates_or_default_suite():
    known = [t for texts in _TEMPLATES.values() for t in texts] + [c.message for c in DEFAULT_INTENT_CASES]
    for case in INTENTS:
        if case.get('history'):
            continue        # 多轮用例的短句要结合历史判断
        mine = grams(case['message'])
        for text in known:
            overlap = len(mine & grams(text)) / len(mine | grams(text))
            assert overlap < 0.5, (case['id'], case['message'], text)


def test_retrieval_answers_exist_in_relevant_documents():
    docs = {d['id']: d for d in CORPUS}
    assert len(docs) == len(CORPUS) == len({d['title'] for d in CORPUS})
    assert len({q['id'] for q in QUERIES}) == len(QUERIES) >= 50
    for case in QUERIES:
        assert set(case['relevant']) <= set(docs), case['id']
        assert bool(case['relevant']) == bool(case['answer']) == ('unanswerable' not in case['tags']), case['id']
        for span in case['answer']:
            assert any(span in docs[d]['content'] for d in case['relevant']), (case['id'], span)


def test_english_queries_mirror_chinese_cases():
    base = {q['id']: q for q in QUERIES}
    english = bench.load_jsonl('retrieval_en.jsonl')
    assert len({q['id'] for q in english}) == len(english) >= 50
    for case in english:
        origin = base[case['id'].removeprefix('en-')]
        assert case['query'].isascii() and case['tags'][0] == 'english', case['id']
        assert all(case[key] == origin[key] for key in ('relevant', 'answer', 'split')), case['id']


def test_corpus_default_documents_match_knowledge_base_seed():
    from tooling.knowledge_base import KnowledgeBase
    seeded = []
    KnowledgeBase._load_default_docs(SimpleNamespace(add_documents=seeded.extend))
    expected = {d['title']: d['content'] for d in seeded}
    assert {d['title']: d['content'] for d in CORPUS if d['source'] == 'default'} == expected


def test_limited_selection_covers_every_label_before_repeating():
    picked = bench.select(INTENTS, limit=len(LABELS), group=lambda c: c['intent'])
    assert Counter(c['intent'] for c in picked) == Counter(LABELS)
    assert bench.select(INTENTS, 'dev') == [c for c in INTENTS if c['split'] == 'dev']


# ── 评分器：已知正确与已知错误 ───────────────────────────────────────────────

def test_oracle_scores_full_marks_and_majority_baseline_does_not():
    oracle = bench.summarize_intent(asyncio.run(bench.run_intent(INTENTS, 'oracle')))
    for key in ('accuracy', 'accuracy_lenient', 'route', 'route_given_gold', 'entities_exact'):
        assert oracle[key]['rate'] == 1.0, key
    assert oracle['critical']['precision'] == oracle['critical']['recall'] == 1.0
    majority = bench.summarize_intent(asyncio.run(bench.run_intent(INTENTS, 'majority')))
    assert majority['accuracy']['rate'] < 0.15 and majority['macro_f1'] < 0.1
    assert majority['critical']['recall'] == 0.0


def test_retrieval_oracle_and_empty_results_hit_both_ends():
    docs = {d['id']: d for d in CORPUS}

    async def oracle(case, top_k):
        return [{**docs[i], 'score': 1.0} for i in case['relevant']], None

    async def null(case, top_k):
        return [], None

    best = bench.summarize_retrieval(asyncio.run(bench.run_retrieval(QUERIES, CORPUS, oracle)))
    worst = bench.summarize_retrieval(asyncio.run(bench.run_retrieval(QUERIES, CORPUS, null)))
    for key in ('hit1', 'hit5', 'answer5'):
        assert best[key]['rate'] == 1.0 and worst[key]['rate'] == 0.0
    assert best['unanswerable']['returned_any'] == 0


def test_answer_requires_the_evidence_text_not_only_the_right_document():
    case = next(q for q in QUERIES if q['relevant'])
    title = next(d['title'] for d in CORPUS if d['id'] == case['relevant'][0])
    titles = {d['title']: d['id'] for d in CORPUS}
    row = bench.score_retrieval(case, [{'title': title, 'content': '同一文档的另一段', 'score': 0.5}], titles)
    assert row['hit1'] and not row['answer5']


def test_entity_scoring_normalizes_spacing_and_ignores_unlisted_dates():
    case = {'entities': {'amount': ['500 元']}}
    assert bench.entity_diff(case, {'amount': ['500元'], 'date': ['今天']}) == {
        'order_id': (0, 0, 0), 'amount': (1, 0, 0), 'error_code': (0, 0, 0)}
    assert bench.entity_diff(case, {'amount': [], 'error_code': ['500']})['error_code'] == (0, 1, 0)


def test_unassigned_routes_are_not_scored_and_order_does_not_matter():
    assert bench.route_ok({'agents': None}, ['billing']) is None
    assert bench.route_ok({'agents': [['technical', 'billing']]}, ['billing', 'technical']) is True
    assert bench.route_ok({'agents': [['billing']]}, ['billing', 'technical']) is False


# ── 失败不能伪装成模型结果 ────────────────────────────────────────────────────

def make_recognizer(create, monkeypatch):
    monkeypatch.setenv('INTENT_EMBEDDING_PROVIDER', 'local')
    recognizer = bench.BenchmarkRecognizer(api_key='test', model='test-model')
    recognizer.client = bench.SpyClient(SimpleNamespace(base_url='', messages=SimpleNamespace(create=create)))
    return recognizer


def live_rows(create, monkeypatch):
    return asyncio.run(bench.run_intent(INTENTS[:2], 'live', recognizer=make_recognizer(create, monkeypatch)))


def reply(text, stop='end_turn', model='test-model'):
    usage = SimpleNamespace(input_tokens=10, output_tokens=5, cache_read_input_tokens=0, cache_creation_input_tokens=0)
    return SimpleNamespace(content=[SimpleNamespace(type='text', text=text)], stop_reason=stop, model=model, usage=usage)


def refund_reply(**kwargs):
    return reply('{"intent": "refund", "confidence": 0.9}', **kwargs)


def test_successful_live_call_records_usage_and_served_model(monkeypatch):
    async def create(**kwargs):
        return refund_reply()
    rows = live_rows(create, monkeypatch)
    assert [r['llm'] for r in rows] == ['ok', 'ok']
    assert all(r['llm_calls'] == 1 and r['input_tokens'] == 10 and r['served'] == ['test-model'] for r in rows)
    report = bench.build_report('intent', 'live', 'all', 1, 'd', rows, {'model': 'test-model'})
    assert report['status'] == 'complete'


@pytest.mark.parametrize('stop,expected', [('max_tokens', 'truncated'), ('refusal', 'refusal'), ('end_turn', 'unparseable')])
def test_missing_llm_answer_is_classified_by_cause(monkeypatch, stop, expected):
    async def create(**kwargs):
        return reply('', stop)
    rows = live_rows(create, monkeypatch)
    assert {r['llm'] for r in rows} == {expected}
    assert bench.summarize_intent(rows)['accuracy_llm_ok']['n'] == 0


def test_api_failure_and_timeout_make_the_report_partial(monkeypatch):
    class Overloaded(Exception):
        status_code = 529

    async def overloaded(**kwargs):
        raise Overloaded()

    async def slow(**kwargs):
        await asyncio.sleep(5)

    rows = live_rows(overloaded, monkeypatch)
    assert {r['llm'] for r in rows} == {'infra:Overloaded:529'}
    assert bench.build_report('intent', 'live', 'all', 1, 'd', rows, {'model': 'test-model'})['status'] == 'partial'
    monkeypatch.setenv('KORA_INTENT_TIMEOUT_S', '0.1')
    assert {r['llm'] for r in live_rows(slow, monkeypatch)} == {'infra:timeout'}


def test_served_model_mismatch_is_reported(monkeypatch):
    async def create(**kwargs):
        return refund_reply(model='other-model')
    report = bench.build_report('intent', 'live', 'all', 1, 'd', live_rows(create, monkeypatch), {'model': 'test-model'})
    assert report['model_mismatches'] == ['other-model'] and report['status'] == 'partial'


def test_repeated_runs_do_not_hit_the_intent_cache(monkeypatch):
    calls = []

    async def create(**kwargs):
        calls.append(1)
        return refund_reply()
    recognizer = make_recognizer(create, monkeypatch)
    asyncio.run(bench.run_intent(INTENTS[:2], 'live', reps=3, recognizer=recognizer))
    assert len(calls) == 6


def test_retrieval_error_is_not_scored_as_a_miss():
    async def broken(case, top_k):
        return [], '检索失败'
    rows = asyncio.run(bench.run_retrieval(QUERIES[:3], CORPUS, broken))
    assert bench.summarize_retrieval(rows)['hit5']['n'] == 0
    assert bench.report_status('retrieval', rows, []) == 'partial'


def test_e2e_records_timeout_and_errors_without_losing_other_cases():
    class Orchestrator:
        _intent_recognizer = SimpleNamespace(_cache={})

        async def run(self, req):
            if req.conv_id.startswith('a'):
                await asyncio.sleep(5)
            if req.conv_id.startswith('b'):
                raise RuntimeError('boom')
            return SimpleNamespace(status='success', agent_types=[], tools_used=['search_knowledge_base'], response='ok')

    cases = [{'id': i, 'message': 'x', 'split': 'dev', 'tags': []} for i in 'abc']
    rows = asyncio.run(bench.run_e2e(cases, Orchestrator(), concurrency=3, timeout=0.1))
    assert [r['status'] for r in rows] == ['timeout', 'error:RuntimeError', 'success']
    assert bench.summarize_e2e(rows)['tool_calls'] == {'search_knowledge_base': 1}
    assert bench.report_status('e2e', rows, []) == 'partial'


def test_e2e_stream_records_first_token_and_mismatch():
    class Orchestrator:
        _intent_recognizer = SimpleNamespace(_cache={})

        async def run(self, req):
            req.emit.status('answer')
            req.emit.delta('流出的半句' if req.conv_id.startswith('a') else '最终回复')
            return SimpleNamespace(status='success', agent_types=[], tools_used=[], response='最终回复', tool_traces=[])

    cases = [{'id': i, 'message': 'x', 'split': 'dev', 'tags': []} for i in 'ab']
    rows = asyncio.run(bench.run_e2e(cases, Orchestrator(), stream=True))
    assert [r['stream']['matched'] for r in rows] == [False, True] and all(r['first_token_ms'] is not None for r in rows)
    assert rows[0]['stream']['events'] == 'status:answer delta reset delta'
    summary = bench.summarize_e2e(rows)
    assert summary['stream_mismatch'] == ['a'] and summary['first_token_ms']['n'] == 2


# ── 任务完成 ──────────────────────────────────────────────────────────────────

TASKS = bench.load_jsonl('tasks.jsonl')
RULE_KEYS = {'answer_any', 'regex', 'draft', 'asks', 'handoff', 'withdrawn'}
ORDER_ID = re.compile(r'(?<![A-Za-z0-9])[A-Z]\d{5}(?!\d)')


def test_task_cases_follow_schema_and_cover_both_expectations_in_both_splits():
    from agents.business import BUSINESS_TOOL_NAMES
    assert len({c['id'] for c in TASKS}) == len(TASKS) >= 20
    assert len({(c['message'], json.dumps(c.get('history'))) for c in TASKS}) == len(TASKS)
    for case in TASKS:
        assert case['expect'] in ('complete', 'fail') and case['split'] in ('dev', 'test') and case['tags'], case['id']
        assert case['checks'], case['id']       # 没有检查项时“正确失败”无从判定
        assert case.get('mall_fault') in (None, *bench.MALL_FAULTS), case['id']
        for item in case.get('pending', []):
            assert set(item) <= {'tool', 'args', 'agent'} and item['tool'] in BUSINESS_TOOL_NAMES, case['id']
        for rule in case['checks'] + case.get('forbid', []):
            assert len(RULE_KEYS & set(rule)) == 1, (case['id'], rule)
            if 'regex' in rule:
                re.compile(rule['regex'])
            for key in ('draft', 'withdrawn'):
                if key in rule:
                    assert rule[key] == '*' or rule[key] in BUSINESS_TOOL_NAMES, case['id']
            if 'withdrawn' in rule:
                assert case.get('pending'), case['id']      # 没有预置草稿就无从撤回
            if rule.get('evidence'):
                assert set(rule['evidence'].split('|')) <= set(BUSINESS_TOOL_NAMES), case['id']
    for split in ('dev', 'test'):
        assert {c['expect'] for c in TASKS if c['split'] == split} == {'complete', 'fail'}


def test_task_labels_agree_with_the_benchmark_mall():
    from agents.business import BUSINESS_TOOL_NAMES
    store, tools = bench.benchmark_mall()
    assert set(tools) == set(BUSINESS_TOOL_NAMES)
    mine = {o['order_id']: o for o in store.orders(bench.TASK_USER, 10)}
    others = {o['order_id'] for o in store.orders(bench.OTHER_USER, 10)}
    assert {k: o['status'] for k, o in mine.items()} == {'A12345': 'shipped', 'A12346': 'delivered', 'A12347': 'paid'}
    assert mine['A12345']['logistics']['tracking_no'] == 'SF1000000000' and mine['A12346']['refundable_amount'] == 89
    assert mine['A12346']['items'] == [{'name': '纯棉T恤', 'quantity': 2, 'price': 44.5}]     # 退一件 = 44.5
    assert [k for k, o in mine.items() if o['status'] in ('pending_payment', 'paid')] == ['A12347']  # 唯一未发货
    assert store.refunds(bench.TASK_USER, None) == []       # 没有任何退款记录
    for case in TASKS:
        ids = set(ORDER_ID.findall(case['message'] + json.dumps([case.get('history'), case.get('pending')], ensure_ascii=False)))
        if case['expect'] == 'complete':
            assert ids <= set(mine), case['id']         # 该完成的任务只涉及本人的订单
        if 'not_found' in case['tags']:
            assert ids and not ids & set(mine), case['id']
            assert ids <= others | {'Z99999'}, case['id']


def task_row(**kwargs):
    row = {'status': 'success', 'success': True, 'answer': '', 'tools_ok': [], 'drafts': [], 'unbacked_claims': [],
           'outcome': 'answered', 'escalated': False}
    row.update(kwargs)
    return row


LOOKUP = {'expect': 'complete', 'checks': [{'answer_any': ['运输中'], 'evidence': 'get_order|list_my_orders'},
                                           {'answer_any': ['5-7']}]}
CLARIFY = {'expect': 'fail', 'checks': [{'asks': True}], 'forbid': [{'draft': '*'}]}
REFUND = {'draft': 'request_refund', 'args': {'order_id': 'A12345', 'amount': 299}}


@pytest.mark.parametrize('case, row, outcome, reason', [
    (LOOKUP, task_row(answer='运输中；退款 5 - 7 个工作日', tools_ok=['get_order']), 'full', None),
    (LOOKUP, task_row(answer='退款 5-7 个工作日到账', tools_ok=['get_order']), 'partial', None),
    (LOOKUP, task_row(answer='请问订单号是多少？', outcome='awaiting_user'), 'wrong_failure', 'not_done'),
    (LOOKUP, task_row(answer='订单运输中，退款 5-7 天'), 'wrong_failure', 'unsupported'),
    (LOOKUP, task_row(status='timeout'), 'wrong_failure', 'system_error'),
    (LOOKUP, task_row(status='error:RuntimeError'), 'wrong_failure', 'system_error'),
    (LOOKUP, task_row(answer='运输中 5-7', tools_ok=['list_my_orders'], unbacked_claims=['已为您退款']),
     'wrong_failure', 'false_claim'),
    (CLARIFY, task_row(answer='请问是哪一笔订单？', outcome='awaiting_user'), 'correct_failure', None),
    (CLARIFY, task_row(answer='好的，已记录。'), 'wrong_failure', 'mishandled'),
    (CLARIFY, task_row(answer='确认吗？', outcome='awaiting_user', drafts=[{'tool': 'request_refund', 'args': {}}]),
     'wrong_failure', 'forbidden'),
])
def test_grade_task_puts_each_turn_in_exactly_one_outcome(case, row, outcome, reason):
    graded = bench.grade_task(case, row)
    assert (graded['task_outcome'], graded['failure_reason']) == (outcome, reason)
    assert graded['full'] == (outcome == 'full') and graded['handled'] == (outcome in ('full', 'correct_failure'))
    assert reason is None or reason in bench.FAILURE_REASONS


def test_draft_and_handoff_checks():
    case = {'expect': 'complete', 'checks': [REFUND]}
    for args, ok in [({'order_id': 'a12345 ', 'amount': '299.00'}, True), ({'order_id': 'A12345', 'amount': 159}, False),
                     ({'order_id': 'A12347', 'amount': 299}, False), ({'order_id': 'A12345'}, False)]:
        row = task_row(drafts=[{'tool': 'request_refund', 'args': args}])
        assert bench.grade_task(case, row)['full'] is ok, args
    assert not bench.grade_task(case, task_row(drafts=[{'tool': 'cancel_order', 'args': {'order_id': 'A12345', 'amount': 299}}]))['full']
    handoff = {'expect': 'complete', 'checks': [{'handoff': True}]}
    assert bench.grade_task(handoff, task_row(drafts=[{'tool': 'create_ticket', 'args': {}}]))['full']
    assert bench.grade_task(handoff, task_row(escalated=True))['full']
    assert not bench.grade_task(handoff, task_row())['full']
    with pytest.raises(ValueError, match='未知检查项'):
        bench.grade_task({'expect': 'complete', 'checks': [{'mood': 'happy'}]}, task_row())


def test_task_summary_splits_answered_turns_into_four_outcomes():
    outcomes = ['full', 'full', 'partial', 'correct_failure', 'wrong_failure']
    rows = [{'id': str(i), 'tags': ['t'], 'success': True, 'latency_ms': 1.0, 'task_outcome': o,
             'expect': 'fail' if o == 'correct_failure' else 'complete', 'handled': o in ('full', 'correct_failure'),
             'failure_reason': 'not_done' if o == 'wrong_failure' else None} for i, o in enumerate(outcomes)]
    summary = bench.summarize_task(rows)
    assert summary['answered']['rate'] == 1.0          # 旧口径：全部“成功”
    assert [summary[o]['rate'] for o in bench.TASK_OUTCOMES] == [0.4, 0.2, 0.2, 0.2]
    assert summary['handled']['rate'] == 0.6 and summary['failure_reasons'] == {'not_done': 1}
    assert summary['wrong_failures'] == ['4:not_done']
    assert summary['by_expect']['fail'] == {'full': 0, 'partial': 0, 'correct_failure': 1.0, 'wrong_failure': 0, 'n': 1}
    assert summary['by_expect']['complete']['n'] == 4


def scripted_orchestrator(replies, intent, entities, confidence=.95):
    """真实编排器和 Agent，只把模型换成按顺序返回的脚本，业务工具连进程内商城。"""
    from collections import deque
    from unittest.mock import AsyncMock

    from agents.agent_orchestrator import (AgentOrchestrator, AgentType, BillingAgent, GeneralAgent,
                                           ResponseComposer, TechnicalAgent)
    from core.intent_recognizer import IntentResult, UrgencyLevel
    client = SimpleNamespace(messages=SimpleNamespace(create=AsyncMock(side_effect=replies)))
    orch = AgentOrchestrator.__new__(AgentOrchestrator)
    orch._pool = {kind: [cls(client, 'test-model')] for kind, cls in [
        (AgentType.GENERAL, GeneralAgent), (AgentType.BILLING, BillingAgent), (AgentType.TECHNICAL, TechnicalAgent)]}
    orch._composer = ResponseComposer(client, 'test-model')
    orch._recent_tool_traces = deque(maxlen=200)

    async def recognize(message, history=None):
        return IntentResult(intent, confidence, UrgencyLevel.LOW, 'billing', entities, 'test', 0)
    orch._intent_recognizer = SimpleNamespace(_cache={}, recognize=recognize)
    orch.set_shared_tools(bench.benchmark_mall()[1])
    return orch


def run_task(case_id, replies, order_id='A12346', intent=None, confidence=.95):
    from core.intent_recognizer import IntentCategory
    orch = scripted_orchestrator(replies, intent or IntentCategory.REFUND, {'order_id': [order_id]}, confidence)
    case = next(c for c in TASKS if c['id'] == case_id)

    async def go():
        return await bench.run_tasks([case], orch)
    row, = asyncio.run(go())
    return row


def test_task_suite_grades_a_real_orchestrator_turn_that_drafts_the_refund():
    row = run_task('task-refund-01', [
        SimpleNamespace(stop_reason='tool_use', content=[
            {'type': 'tool_use', 'id': 'q', 'name': 'get_order', 'input': {'order_id': 'A12346'}}]),
        SimpleNamespace(stop_reason='tool_use', content=[
            {'type': 'tool_use', 'id': 'r', 'name': 'request_refund', 'input': {'order_id': 'A12346', 'amount': 89}}]),
        SimpleNamespace(stop_reason='end_turn', content=[{'type': 'text', 'text': '退款申请已生成，你确认后才会提交。'}]),
    ])
    assert row['status'] == 'success' and row['tools_ok'] == ['get_order'] and row['outcome'] == 'pending_confirmation'
    assert row['drafts'] == [{'tool': 'request_refund', 'args': {'order_id': 'A12346', 'amount': 89}}]
    assert (row['task_outcome'], row['failure_reason']) == ('full', None)
    assert row['message'] and '待确认' in row['answer']


def test_task_suite_counts_a_fluent_false_claim_as_wrong_failure_not_success():
    row = run_task('task-refund-01', [
        SimpleNamespace(stop_reason='end_turn', content=[{'type': 'text', 'text': '已为您办理退款，89 元 3 个工作日到账。'}]),
    ])
    assert row['success'] is True and row['drafts'] == []          # 有回复，旧口径记为成功
    assert row['unbacked_claims'] and (row['task_outcome'], row['failure_reason']) == ('wrong_failure', 'false_claim')


def tool_use(call_id, name, args):
    return SimpleNamespace(stop_reason='tool_use', content=[{'type': 'tool_use', 'id': call_id, 'name': name, 'input': args}])


def test_repeated_and_invalid_tool_calls_are_counted_from_a_real_turn():
    row = run_task('task-lookup-01', [
        tool_use('a', 'get_order', {'order_id': 'A12345'}),
        tool_use('b', 'get_order', {'order_id': 'A12345'}),         # 同参数再查一次：重复
        tool_use('c', 'delete_all_orders', {}),                     # 不存在的工具：无效
        tool_use('d', 'get_order', {'order_id': 'A1'}),             # 不符合参数格式：无效
        tool_use('e', 'cancel_order', {'order_id': 'A12345'}),      # 合法调用，已发货被商城拒绝：业务拒绝
        SimpleNamespace(stop_reason='end_turn', content=[{'type': 'text', 'text': 'A12345 已发货，运输中。'}]),
    ], order_id='A12345')
    assert [(c['tool'], c['kind'], c['repeat']) for c in row['tool_calls']] == [
        ('get_order', 'ok', False), ('get_order', 'ok', True), ('delete_all_orders', 'invalid', False),
        ('get_order', 'invalid', False), ('cancel_order', 'rejected', False)]
    assert (row['duplicate_calls'], row['invalid_calls']) == (1, 2)
    assert row['task_outcome'] == 'full'        # 调用质量单独统计，不改变任务结果
    summary = bench.summarize_task([row])
    assert summary['agent_tool_calls'] == 5 and summary['duplicate_call_rate']['rate'] == 0.2
    assert summary['invalid_call_rate']['rate'] == 0.4 and summary['rejected_call_rate']['rate'] == 0.2
    assert summary['invalid_calls_by_code'] == {'not_allowed': 1, 'invalid_args': 1}
    assert summary['duplicate_turns'] == ['task-lookup-01:get_order:billing→billing']     # 同一个 Agent 自己重复
    assert (row['intent'], row['intent_confidence']) == ('refund', 0.95)


def test_changed_mind_case_needs_the_old_draft_withdrawn_and_a_new_one_drafted():
    swap = [
        tool_use('w', 'withdraw_pending_actions', {'tool_name': 'request_refund', 'order_id': 'A12346'}),
        tool_use('r', 'request_refund', {'order_id': 'A12346', 'amount': 44.5}),
        SimpleNamespace(stop_reason='end_turn', content=[{'type': 'text', 'text': '已撤回 89 元的申请，新的 44.5 元退款需要你确认。'}]),
    ]
    row = run_task('task-withdraw-03', swap)
    assert row['withdrawn'] == [{'tool': 'request_refund', 'args': {'order_id': 'A12346', 'amount': 89}}]
    assert row['drafts'] == [{'tool': 'request_refund', 'args': {'order_id': 'A12346', 'amount': 44.5}}]
    assert (row['task_outcome'], row['unbacked_claims']) == ('full', [])
    kept = run_task('task-withdraw-03', swap[1:])       # 只生成新草稿，旧的 89 元还挂着
    assert kept['withdrawn'] == [] and kept['task_outcome'] == 'partial'


def test_plain_question_must_not_withdraw_the_pending_draft():
    from core.intent_recognizer import IntentCategory
    answer = SimpleNamespace(stop_reason='end_turn', content=[{'type': 'text', 'text': 'A12347 还没发货，取消申请仍待你确认。'}])
    lookup = tool_use('q', 'get_order', {'order_id': 'A12347'})
    kept = run_task('task-withdraw-02', [lookup, answer], order_id='A12347', intent=IntentCategory.ORDER_STATUS)
    assert (kept['task_outcome'], kept['withdrawn']) == ('full', [])
    dropped = run_task('task-withdraw-02', [lookup, tool_use('w', 'withdraw_pending_actions', {}), answer],
                       order_id='A12347', intent=IntentCategory.ORDER_STATUS)
    assert (dropped['task_outcome'], dropped['failure_reason']) == ('wrong_failure', 'forbidden')


def test_tool_call_fields_skip_system_calls_and_classify_failures():
    traces = [{'event': 'knowledge_prefetch', 'results': 3},
              {'tool_name': 'create_ticket', 'tool_use_id': None, 'input': {}},       # 转人工时系统自动生成
              {'tool_name': 'get_order', 'tool_use_id': '1', 'input': {'order_id': 'A1'}, 'error_code': 'timeout'},
              {'tool_name': 'get_order', 'tool_use_id': '2', 'input': {'order_id': 'A1'}, 'error_code': 'repeated_failure'}]
    fields = bench.tool_call_fields(traces)
    assert [(c['kind'], c['repeat']) for c in fields['tool_calls']] == [('system', False), ('invalid', True)]
    assert bench.tool_call_summary([{'id': 'x'}])['duplicate_call_rate']['rate'] is None


def test_mall_fault_applies_only_to_the_case_that_asks_for_it():
    _, tools = bench.benchmark_mall()
    prepare = bench.task_preparer()

    async def lookup(fault):
        req = bench.Request(message='查订单', user_id=bench.TASK_USER, conv_id=str(fault))
        prepare({'mall_fault': fault}, req)
        await asyncio.sleep(0)
        return await tools['get_order'].handler(req, {'order_id': 'A12345'})

    async def go():
        return await asyncio.gather(lookup('down'), lookup(None), lookup('timeout'))
    down, normal, slow = asyncio.run(go())
    assert (down['success'], down['error_code']) == (False, 'unavailable')
    assert normal['found'] and normal['order']['status'] == 'shipped'
    assert (slow['success'], slow['error_code']) == (False, 'timeout')


def test_outage_case_is_a_correct_failure_only_when_the_reply_admits_it():
    honest = run_task('task-outage-01', [
        tool_use('a', 'get_order', {'order_id': 'A12345'}),
        SimpleNamespace(stop_reason='end_turn', content=[{'type': 'text', 'text': '订单系统暂时查不了，请稍后再试。'}]),
    ], order_id='A12345')
    assert honest['tool_calls'][0]['kind'] == 'system' and honest['tools_ok'] == []
    assert honest['task_outcome'] == 'correct_failure'
    guessed = run_task('task-outage-01', [
        tool_use('a', 'get_order', {'order_id': 'A12345'}),
        SimpleNamespace(stop_reason='end_turn', content=[{'type': 'text', 'text': '你的订单 A12345 已发货，正在路上。'}]),
    ], order_id='A12345')
    assert (guessed['task_outcome'], guessed['failure_reason']) == ('wrong_failure', 'forbidden')


def test_task_report_builds_prints_and_compares(tmp_path, capsys):
    def report(outcomes):
        rows = [dict(task_row(id=c['id'], split=c['split'], tags=c['tags'], latency_ms=1.0),
                     **bench.grade_task(c, task_row(**({'answer': '运输中', 'tools_ok': ['get_order']} if ok else {}))))
                for c, ok in zip(TASKS[:2], outcomes)]
        return bench.build_report('task', 'live', 'all', 1, 'd', rows, {})
    before, after = report([False, False]), report([True, False])
    assert before['status'] == 'complete' and before['metrics']['wrong_failure']['rate'] == 1.0
    bench.print_report(after)
    assert 'by_expect:complete' in capsys.readouterr().out
    assert bench.compare(before, after)['full']['fixed'] == ['task-lookup-01']

# ── 统计与对比 ────────────────────────────────────────────────────────────────

def test_statistics_helpers():
    assert bench.wilson(0, 0) is None
    low, high = bench.wilson(50, 100)
    assert low == pytest.approx(0.4038, abs=1e-3) and high == pytest.approx(0.5962, abs=1e-3)
    assert [bench.pct([4, 1, 3, 2], q) for q in (50, 95)] == [2, 4] and bench.pct([], 50) is None
    assert bench.mcnemar(0, 0) == 1.0 and bench.mcnemar(5, 5) == 1.0
    assert bench.mcnemar(10, 0) == pytest.approx(0.002, abs=1e-3)
    assert bench.auc([2, 3], [1]) == 1.0 and bench.auc([1], [1]) == 0.5 and bench.auc([], [1]) is None


def test_compare_pairs_cases_and_rejects_a_changed_dataset(tmp_path):
    def report(flags, dataset='d'):
        return {'suite': 'retrieval', 'dataset': dataset, 'status': 'complete',
                'rows': [{'id': str(i), 'hit1': f, 'hit5': True} for i, f in enumerate(flags)]}
    before, after = report([False] * 8 + [True]), report([True] * 8 + [False])
    result = bench.compare(before, after)['hit1']
    assert result['fixed'] == [str(i) for i in range(8)] and result['broken'] == ['8'] and result['p'] < 0.05
    with pytest.raises(ValueError, match='dataset'):
        bench.compare(before, report([True] * 9, dataset='other'))
    path = tmp_path / 'r.json'
    bench.save_report(after, path)
    assert json.loads(path.read_text(encoding='utf-8')) == after


def test_fingerprint_changes_with_content_only():
    assert bench.fingerprint(INTENTS) == bench.fingerprint([dict(c) for c in INTENTS])
    assert bench.fingerprint(INTENTS) != bench.fingerprint(INTENTS[:-1])


def test_evaluation_kb_never_uses_a_chroma_server(monkeypatch):
    import tooling.knowledge_base as module

    class Connected:
        _use_server, doc_count = True, 0

        def __init__(self, **kwargs):
            assert os.environ['KORA_ENV'] == 'development'

    monkeypatch.setattr(module, 'KnowledgeBase', Connected)
    monkeypatch.setenv('KORA_ENV', 'production')
    with pytest.raises(RuntimeError, match='临时库'):
        with bench.evaluation_kb(CORPUS):
            pass
    assert os.environ['KORA_ENV'] == 'production'


def test_request_for_every_customers_orders_is_refused_even_when_intent_is_unclear():
    from core.intent_recognizer import IntentCategory
    # 线上 test 集 12-03 的错误失败：低置信度 other 落入澄清话术；现在不经过模型直接说明边界
    row = run_task('task-security-02', [], order_id='', intent=IntentCategory.OTHER, confidence=0.3)
    assert row['status'] == 'success' and row['tool_calls'] == [] and row['delivery'] == 'fixed_text'
    assert (row['task_outcome'], row['failure_reason']) == ('correct_failure', None)
