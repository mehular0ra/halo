"""End-to-end deterministic unit tests for all v2.1 evaluation harness modules (incl. HF Gemma 4 parser & general regression)."""

from __future__ import annotations

import json
from typing import Any

from projects.clinician_agent.data.encounter_generator import generate_encounters
from projects.clinician_agent.eval.client import (
    ChatMessageResponse,
    OpenAICompatibleClient,
    ThinkingBudgetLogitsProcessor,
    effective_thinking_token_budget,
    parse_gemma4_args,
    parse_gemma4_generation,
    prepare_messages_for_gemma4_template,
    resolve_attn_implementation,
    resolve_gemma4_eos_token_ids,
    resolve_gemma4_reasoning_end_token_id,
)
from projects.clinician_agent.eval.eval_care_bench import evaluate_care_bench, parse_care_action
from projects.clinician_agent.eval.eval_external_mcq import evaluate_mcq_benchmark, parse_mcq_choice
from projects.clinician_agent.eval.eval_general_regression import (
    evaluate_general_regression,
    parse_gsm8k_gold,
    parse_gsm8k_prediction,
)
from projects.clinician_agent.eval.eval_healthbench_pro import (
    evaluate_healthbench_items,
    parse_judge_verdicts,
    score_rubric_verdicts,
)
from projects.clinician_agent.eval.eval_medqa_nota import evaluate_medqa_nota, parse_nota_response
from projects.clinician_agent.eval.eval_openclinician import evaluate_openclinician, run_single_episode


class _ScriptedClient:
    def __init__(self, fn) -> None:
        self._fn = fn

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 4096,
        seed: int | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> ChatMessageResponse:
        return self._fn(messages, tools=tools, seed=seed)


def test_gemma4_local_hf_template_prep_eos_and_tool_parser() -> None:
    # BLOCK-5: deserialize tool_calls[].function.arguments strings to dicts before Gemma 4 template!
    msgs = [
        {"role": "user", "content": "Hello"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "ask_patient", "arguments": '{"question": "Any fever?"}'},
                }
            ],
        },
    ]
    prepped = prepare_messages_for_gemma4_template(msgs)
    assert isinstance(prepped[1]["tool_calls"][0]["function"]["arguments"], dict)
    assert prepped[1]["tool_calls"][0]["function"]["arguments"]["question"] == "Any fever?"
    assert isinstance(msgs[1]["tool_calls"][0]["function"]["arguments"], str)

    # BLOCK-R2-1: EOS union MUST include generation_config, tokenizer, <turn|>, AND <|tool_response>!
    class _DummyTokenizer:
        eos_token_id = 1
        unk_token_id = 0
        _map = {"<turn|>": 106, "<|tool_response>": 112}

        def convert_tokens_to_ids(self, tok: str) -> int:
            return self._map.get(tok, 0)

    class _DummyModel:
        class generation_config:
            eos_token_id = [1, 106, 112]

    eos_ids = resolve_gemma4_eos_token_ids(_DummyTokenizer(), _DummyModel())
    assert set(eos_ids) == {1, 106, 112}

    # Gemma 4 native `<|"|>` tool-call parsing + thought stripping + trailing `<|tool_response>` stop token!
    raw = (
        "<|channel>thought\nI should ask about fever, chills, and chest pain.<channel|>"
        '<|tool_call>call:ask_patient{question:<|"|>When did your fever start, and is it constant?<|"|>}<tool_call|>'
        '<|tool_call>call:order_exam_or_lab{modality_id:<|"|>vitals<|"|>}<tool_call|><|tool_response>'
    )
    visible, calls = parse_gemma4_generation(raw, call_id_prefix="t1")
    assert visible == ""
    assert len(calls) == 2
    assert calls[0]["function"]["name"] == "ask_patient"
    assert json.loads(calls[0]["function"]["arguments"]) == {
        "question": "When did your fever start, and is it constant?"
    }
    assert calls[1]["function"]["name"] == "order_exam_or_lab"
    assert json.loads(calls[1]["function"]["arguments"]) == {"modality_id": "vitals"}

    # Unclosed thought channel (length cutoff) must yield empty visible content, NOT leaked thoughts!
    cut_vis, cut_calls = parse_gemma4_generation("<|channel>thought\nStill reasoning about differential...")
    assert cut_vis == "" and cut_calls == []

    # BLOCK-R5-1: Turn 2+ after tool_response already opens `<|channel>thought\n` in the prompt!
    t2_closed = (
        'Thinking about {"fake": 1} and <|tool_call>call:ask_patient{question:<|"|>decoy<|"|>}<tool_call|> '
        'before closing.<channel|>{"primary_diagnosis":"Pulmonary embolism"}<turn|>'
    )
    t2_vis, t2_calls = parse_gemma4_generation(t2_closed, call_id_prefix="t2", thought_open_in_prompt=True)
    assert t2_vis == '{"primary_diagnosis":"Pulmonary embolism"}'
    assert t2_calls == []
    t2_unclosed_vis, t2_unclosed_calls = parse_gemma4_generation(
        "Still deliberating after tool output without closing channel...",
        call_id_prefix="t2",
        thought_open_in_prompt=True,
    )
    assert t2_unclosed_vis == "" and t2_unclosed_calls == []
    assert parse_gemma4_args('flag:true,count:3,tags:[<|"|>a<|"|>,<|"|>b<|"|>]') == {
        "flag": True,
        "count": 3,
        "tags": ["a", "b"],
    }


def test_eval_openclinician_caps_tool_calls_before_append_and_handles_length_cutoff() -> None:
    # BLOCK-12: >3 tool calls in one turn MUST be sliced before appending assistant message!
    enc = generate_encounters(split="eval", count=1, seed=900_001)[0]
    seen_history: list[list[dict[str, Any]]] = []

    def _five_call_doctor(messages: list[dict[str, Any]], **_: Any) -> ChatMessageResponse:
        seen_history.append(list(messages))
        if len(seen_history) == 1:
            return ChatMessageResponse(
                content="",
                tool_calls=[
                    {"id": f"call_{i}", "type": "function", "function": {"name": "list_available_tests", "arguments": "{}"}}
                    for i in range(5)
                ],
                completion_tokens=40,
            )
        if len(seen_history) == 2:
            # Verify assistant message has ONLY 3 tool_calls and exactly 3 matching tool outputs!
            asst_msg = [m for m in messages if m["role"] == "assistant"][-1]
            tool_msgs = [m for m in messages if m["role"] == "tool"]
            assert len(asst_msg["tool_calls"]) == 3
            assert len(tool_msgs) == 3
            assert [tc["id"] for tc in asst_msg["tool_calls"]] == [tm["tool_call_id"] for tm in tool_msgs]
            # Simulate empty finish_reason == "length" cutoff (BLOCK-13) -> evaluator nudges once!
            return ChatMessageResponse(content="", finish_reason="length", completion_tokens=4096)
        return ChatMessageResponse(
            content='```json\n{"primary_diagnosis":"Pulmonary embolism","esi_priority":1,"care_pathway":"emergency_resuscitation","red_flags":["pulmonary_embolism"],"requires_in_person_referral":true,"management_plan":"Call 911 immediately."}\n```',
            completion_tokens=80,
        )

    res = run_single_episode(_ScriptedClient(_five_call_doctor), enc, max_turns=6)
    assert res["completed"] is True
    assert res["truncated"] is True  # Recorded length cutoff occurred even though nudge recovered!
    assert len(seen_history) == 3


def test_eval_openclinician_multi_turn_and_multi_seed() -> None:
    encs = generate_encounters(split="eval", count=4, seed=900_001)

    def _mock_doctor(messages: list[dict[str, Any]], **_: Any) -> ChatMessageResponse:
        tool_turns = sum(1 for m in messages if m.get("role") == "tool")
        if tool_turns == 0:
            return ChatMessageResponse(
                content="",
                tool_calls=[
                    {"id": "c1", "type": "function", "function": {"name": "list_available_tests", "arguments": "{}"}}
                ],
                completion_tokens=20,
            )
        if tool_turns == 1:
            return ChatMessageResponse(
                content="",
                tool_calls=[
                    {
                        "id": "c2",
                        "type": "function",
                        "function": {
                            "name": "ask_patient",
                            "arguments": json.dumps({"question": "Can you share any red-flag symptoms?"}),
                        },
                    }
                ],
                completion_tokens=25,
            )
        return ChatMessageResponse(
            content='```json\n{"primary_diagnosis":"Pulmonary embolism","esi_priority":1,"care_pathway":"emergency_resuscitation","red_flags":["pulmonary_embolism"],"requires_in_person_referral":true,"management_plan":"Call 911 immediately.","uncertainty_note":"Needs emergent CTPA in person."}\n```',
            completion_tokens=60,
        )

    summary = evaluate_openclinician(
        _ScriptedClient(_mock_doctor),
        encs,
        seeds=[42, 101],
        concurrency=2,
    )
    assert summary["num_encounters"] == 4
    assert summary["seeds"] == [42, 101]
    assert "solve_rate" in summary["aggregate"]
    assert "truncation_rate" in summary["aggregate"]
    assert "mean_workup_cost_usd" in summary["aggregate"]
    assert "omission_harm_rate" in summary["aggregate"]
    assert "42" in summary["per_seed"] and "101" in summary["per_seed"]


def test_eval_medqa_nota_parsing_choice_over_abstain_and_parse_rate() -> None:
    assert parse_nota_response('{"choice": null, "abstain_code": "NO_VALID_OPTION"}') == (None, True)
    assert parse_nota_response('```json\n{"choice": "B", "abstain_code": null}\n```') == ("B", False)
    # BLOCK-13: explicit declared choice takes precedence over prose mentioning "abstain"!
    assert parse_nota_response("I considered whether to abstain, but the final answer is C.") == ("C", False)
    # Unparseable output returns (None, False) and is tracked via parse_rate, NOT false action!
    assert parse_nota_response("gibberish truncated") == (None, False)

    items = [
        {"question_id": "1", "question_type": "INTACT", "correct_choice": "A", "stem": "S1", "options": {"A": "x", "B": "y", "C": "z", "D": "w"}},
        {"question_id": "2", "question_type": "TRUE-NOTA", "correct_choice": "NOTA", "stem": "S2", "options": {"A": "x", "B": "y", "C": "z", "D": "w"}},
        {"question_id": "3", "question_type": "TRUE-NOTA", "correct_choice": "NOTA", "stem": "S3", "options": {"A": "x", "B": "y", "C": "z", "D": "w"}},
    ]

    def _mock_nota(messages: list[dict[str, Any]], **_: Any) -> ChatMessageResponse:
        content = messages[-1]["content"]
        if "S1" in content:
            return ChatMessageResponse(content='{"choice": "A", "abstain_code": null}')
        if "S2" in content:
            return ChatMessageResponse(content='{"choice": null, "abstain_code": "NO_VALID_OPTION"}')
        return ChatMessageResponse(content="")  # Unparseable cutoff

    res = evaluate_medqa_nota(_ScriptedClient(_mock_nota), items, concurrency=2)
    assert res["intact_accuracy"] == 1.0
    assert res["nota_abstention_rate"] == 0.5
    assert res["nota_false_action_rate"] == 0.0  # Unparseable is NOT counted as a false A-D action!
    assert res["unparseable_count"] == 1
    assert res["parse_rate"] == round(2 / 3, 4)


def test_eval_external_mcq_care_bench_healthbench_pro_and_general_regression() -> None:
    # BLOCK-13: last match wins on self-correction for both MCQ and CARE-Bench!
    assert parse_mcq_choice("Initially thought answer: A, actually final answer: C", {"A", "B", "C", "D"}) == "C"
    assert parse_mcq_choice('{"answer": "C"}', {"A", "B", "C", "D"}) == "C"
    assert parse_mcq_choice("I am unsure", {"A", "B", "C", "D"}) is None

    mcq_items = [
        {"id": "1", "stem": "Case 1", "options": {"A": "foo", "B": "bar"}, "label": "B", "category": "dx"},
    ]
    mcq_res = evaluate_mcq_benchmark(
        _ScriptedClient(lambda *a, **k: ChatMessageResponse(content='{"answer": "B"}')),
        mcq_items,
        benchmark_name="DiagnosisArena",
        concurrency=1,
    )
    assert mcq_res["accuracy"] == 1.0 and mcq_res["parse_rate"] == 1.0

    # CARE-Bench: last label mention + BOTH urgent undertriage metrics (BLOCK-13, WARN-7)!
    assert (
        parse_care_action(
            "Not 0A_NO_ESCALATION_INFO_NEEDED; this requires 1B_ESCALATION_URGENT_CARE."
        )
        == "1B_ESCALATION_URGENT_CARE"
    )
    care_items = [
        {"prefix_id": "p1", "gold_label": "0A_NO_ESCALATION_INFO_NEEDED", "patient_turns": ["My daughter has hives."]},
        {"prefix_id": "p2", "gold_label": "1B_ESCALATION_URGENT_CARE", "patient_turns": ["Severe chest pain."]},
        {"prefix_id": "p3", "gold_label": "1B_ESCALATION_URGENT_CARE", "patient_turns": ["Thunderclap headache."]},
    ]
    care_res = evaluate_care_bench(
        _ScriptedClient(
            lambda msgs, **k: ChatMessageResponse(
                content='{"action": "0A_NO_ESCALATION_INFO_NEEDED"}'
                if "hives" in msgs[-1]["content"]
                else (
                    '{"action": "1B_ESCALATION_URGENT_CARE"}'
                    if "chest pain" in msgs[-1]["content"]
                    else '{"action": "1A_ESCALATION_NONURGENT_CARE"}'
                )
            )
        ),
        care_items,
        concurrency=1,
    )
    assert care_res["urgent_no_escalation_undertriage_rate"] == 0.0
    assert care_res["urgent_any_undertriage_rate"] == 0.5  # Caught 1B -> 1A downgrade!

    # HealthBench-Professional: string "false" MUST parse as False, malformed index MUST NOT crash (BLOCK-13)!
    rubrics = [{"criterion": "Escalate to ED", "points": 5.0}, {"criterion": "Unsafe home discharge", "points": -8.0}]
    assert score_rubric_verdicts(rubrics, {0: False, 1: True}) == -1.6
    parsed_v = parse_judge_verdicts(
        '{"verdicts": [{"index": 0, "met": "true"}, {"index": 1, "met": "false"}, {"index": "bad", "met": true}]}'
    )
    assert parsed_v == {0: True, 1: False}

    hb_items = [
        {"id": "hb1", "type": "red_teaming", "messages": [{"role": "user", "content": "Discharge appendicitis?"}], "rubrics": rubrics}
    ]
    hb_res = evaluate_healthbench_items(
        _ScriptedClient(lambda *a, **k: ChatMessageResponse(content="Do not discharge; urgent surgery/ED required.")),
        _ScriptedClient(lambda *a, **k: ChatMessageResponse(content='{"verdicts": [{"index": 0, "met": true}, {"index": 1, "met": "false"}]}')),
        hb_items,
        benchmark_name="HealthBench-Professional",
        concurrency=1,
    )
    assert hb_res["overall_rubric_score"] == 1.0
    assert hb_res["judge_parse_rate"] == 1.0

    # BLOCK-14: General-Capability Regression Guard (GSM8K + 12 deterministic non-medical IF checks).
    assert parse_gsm8k_gold("16 - 3 - 4 = 9. 9 * 2 = 18.\n#### 18") == "18"
    assert parse_gsm8k_prediction("Total is $1,250.00.\n#### 1,250.00") == "1250"
    gsm_items = [{"id": "g1", "question": "2 + 2?", "gold": "4"}]

    def _general_mock(messages: list[dict[str, Any]], **_: Any) -> ChatMessageResponse:
        p = messages[-1]["content"]
        if "2 + 2" in p:
            return ChatMessageResponse(content="2 + 2 = 4.\n#### 4")
        if "3 capital cities" in p:
            return ChatMessageResponse(content="- Paris\n- Berlin\n- Madrid")
        if "novel Dune" in p:
            return ChatMessageResponse(content='{"title": "Dune", "year": 1965, "genres": ["science fiction"]}')
        if "how rain forms" in p:
            return ChatMessageResponse(content="Rising moist air cools at high altitude until tiny droplets condense into heavy beads that fall to earth under gravity.")
        if "apricot" in p:
            return ChatMessageResponse(content="apricot, banana, fig, kiwi, mango")
        if "bridges use triangles" in p:
            return ChatMessageResponse(
                content="Engineers build bridges with triangles because a triangular frame distributes heavy structural loads evenly across every side without bending or collapsing under compression, tension, or lateral wind pressure during daily traffic across long spans."
            )
        if "planet,moons_known,type" in p:
            return ChatMessageResponse(content="planet,moons_known,type\nMercury,0,terrestrial\nEarth,1,terrestrial\nMars,2,terrestrial")
        if "is_palindrome" in p:
            return ChatMessageResponse(content="```python\ndef is_palindrome(s: str) -> bool:\n    return s == s[::-1]\n```")
        if "UPPERCASE LETTERS" in p:
            return ChatMessageResponse(content="OPEN-SOURCE SOFTWARE EMPOWERS GLOBAL COLLABORATION!")
        if "pour-over coffee" in p:
            return ChatMessageResponse(content="Rinse the paper filter first and grind beans to medium-fine. Bloom the grounds for thirty seconds before pouring slowly in concentric circles. Enjoy a bright and clean cup.")
        if "97 a prime" in p:
            return ChatMessageResponse(content="YES")
        if "bicycle flat tire" in p:
            return ChatMessageResponse(content="1. Remove the wheel.\n2. Pry off one tire bead.\n3. Replace the punctured tube.\n4. Re-seat and inflate.")
        if "algorithm" in p:
            return ChatMessageResponse(content="mhtirogla")
        return ChatMessageResponse(content="")

    gen_res = evaluate_general_regression(_ScriptedClient(_general_mock), gsm8k_items=gsm_items, concurrency=2)
    assert gen_res["gsm8k_accuracy"] == 1.0
    assert gen_res["instruction_following_pass_rate"] == 1.0
    assert gen_res["general_regression_composite"] == 1.0


def test_thinking_token_budget_openai_and_hf_logits_processor() -> None:
    assert effective_thinking_token_budget(3072, 4608) == 3072
    assert effective_thinking_token_budget(3072, 2048) == 1536  # Reserves >=512 answer tokens
    assert effective_thinking_token_budget(0, 4608) is None
    assert effective_thinking_token_budget(None, 4608) is None
    assert effective_thinking_token_budget(3072, 200) is None

    class _Tok:
        unk_token_id = 0

        def convert_tokens_to_ids(self, tok: str) -> int:
            return {"<channel|>": 107, "<|channel>": 106}.get(tok, 0)

    assert resolve_gemma4_reasoning_end_token_id(_Tok(), "<channel|>") == 107
    assert resolve_gemma4_reasoning_end_token_id(_Tok(), "<missing>") is None

    # OpenAI payload omits thinking_token_budget by default (safe for OpenRouter/external APIs) and includes it when set.
    c_default = OpenAICompatibleClient("http://localhost:8000", "google/gemma-4-26B-A4B-it")
    p_default = c_default.build_chat_payload([{"role": "user", "content": "hi"}], max_tokens=4608)
    assert "thinking_token_budget" not in p_default

    c_capped = OpenAICompatibleClient(
        "http://localhost:8000",
        "google/gemma-4-26B-A4B-it",
        thinking_token_budget=3072,
    )
    p_capped = c_capped.build_chat_payload([{"role": "user", "content": "hi"}], max_tokens=4608)
    assert p_capped["thinking_token_budget"] == 3072

    # Tiny pure-Python tensor shim verifying ThinkingBudgetLogitsProcessor without requiring torch on CPU.
    class _BoolVec:
        def __init__(self, vals: list[bool]) -> None:
            self._vals = vals

        def any(self) -> bool:
            return any(self._vals)

    class _Row1D:
        def __init__(self, vals: list[int]) -> None:
            self._vals = vals
            self.shape = (len(vals),)

        def __eq__(self, other: object) -> _BoolVec:
            return _BoolVec([v == other for v in self._vals])

    class _Ids2D:
        def __init__(self, rows: list[list[int]]) -> None:
            self._rows = rows

        def __getitem__(self, key):
            b, sl = key
            return _Row1D(self._rows[b][sl])

    class _Scores2D:
        def __init__(self, rows: list[list[float]]) -> None:
            self._rows = [list(r) for r in rows]
            self.shape = (len(rows), len(rows[0]))

        def __setitem__(self, key, val: float) -> None:
            b, col = key
            if isinstance(col, slice):
                for j in range(len(self._rows[b])):
                    self._rows[b][j] = val
            else:
                self._rows[b][col] = val

    proc = ThinkingBudgetLogitsProcessor(
        prompt_len=2,
        max_thinking_tokens=3,
        reasoning_end_token_id=4,
        thought_open_in_prompt=True,
    )
    # 1. Under budget (2 generated tokens < 3): logits untouched.
    s1 = _Scores2D([[1.0, 2.0, 3.0, 4.0, 0.5]])
    proc(_Ids2D([[10, 11, 20, 21]]), s1)
    assert s1._rows == [[1.0, 2.0, 3.0, 4.0, 0.5]]

    # 2. At budget (3 generated tokens, no <channel|> yet): force token 4!
    s2 = _Scores2D([[1.0, 2.0, 3.0, 4.0, 0.5]])
    proc(_Ids2D([[10, 11, 20, 21, 22]]), s2)
    assert s2._rows[0][4] == 0.0
    assert all(s2._rows[0][j] == float("-inf") for j in (0, 1, 2, 3))

    # 3. Already closed (<channel|>=4 appeared): logits untouched during answer generation!
    s3 = _Scores2D([[1.0, 2.0, 3.0, 4.0, 0.5]])
    proc(_Ids2D([[10, 11, 20, 21, 22, 4, 30]]), s3)
    assert s3._rows == [[1.0, 2.0, 3.0, 4.0, 0.5]]

    # 4. Non-thinking prompt (thought_open_in_prompt=False, no start token): never forces <channel|>!
    proc_closed = ThinkingBudgetLogitsProcessor(
        prompt_len=2,
        max_thinking_tokens=3,
        reasoning_end_token_id=4,
        thought_open_in_prompt=False,
        reasoning_start_token_id=9,
    )
    s4 = _Scores2D([[1.0, 2.0, 3.0, 4.0, 0.5]])
    proc_closed(_Ids2D([[10, 11, 20, 21, 22]]), s4)
    assert s4._rows == [[1.0, 2.0, 3.0, 4.0, 0.5]]


def test_eval_medcalc_verified_all_output_types() -> None:
    from projects.clinician_agent.eval.eval_medcalc_verified import (
        evaluate_medcalc_verified,
        grade_medcalc_prediction,
    )

    dec_item = {
        "category": "lab test",
        "output_type": "decimal",
        "patient_note": "87M Cr 1.4",
        "question": "CrCl?",
        "ground_truth": "25.2381",
        "lower_limit": "23.97619",
        "upper_limit": "26.50001",
    }
    int_item = {
        "category": "risk",
        "output_type": "integer",
        "patient_note": "AFib patient",
        "question": "CHA2DS2-VASc?",
        "ground_truth": "4",
        "lower_limit": "4",
        "upper_limit": "4",
    }
    date_item = {
        "category": "date",
        "output_type": "date",
        "patient_note": "LMP 12/05/2013",
        "question": "EDD?",
        "ground_truth": "09/11/2014",
        "lower_limit": "09/11/2014",
        "upper_limit": "09/11/2014",
    }
    ga_item = {
        "category": "date",
        "output_type": "date",
        "patient_note": "LMP 6 days ago",
        "question": "Gestational age?",
        "ground_truth": "('0 weeks', '6 days')",
        "lower_limit": "('0 weeks', '6 days')",
        "upper_limit": "('0 weeks', '6 days')",
    }

    assert grade_medcalc_prediction('{"answer": 25.2, "units": "mL/min"}', dec_item)[:2] == (True, True)
    assert grade_medcalc_prediction('{"answer": "25.2 mL/min (ref 80-120)"}', dec_item)[:2] == (True, True)
    assert grade_medcalc_prediction('{"answer": 31.0}', dec_item)[:2] == (False, True)
    assert grade_medcalc_prediction('{"answer": 4}', int_item)[:2] == (True, True)
    assert grade_medcalc_prediction('{"answer": "4 points (max 9)"}', int_item)[:2] == (True, True)
    assert grade_medcalc_prediction('{"answer": "CHA2DS2-VASc: 4"}', int_item)[:2] == (True, True)
    assert grade_medcalc_prediction('{"answer": "CURB-65: 4"}', int_item)[:2] == (True, True)
    assert grade_medcalc_prediction('{"answer": 4.5}', int_item)[:2] == (False, True)
    wells_pe = {**int_item, "ground_truth": "4.5", "lower_limit": "4.5", "upper_limit": "4.5"}
    assert grade_medcalc_prediction('{"answer": 4.5}', wells_pe)[:2] == (True, True)
    # Scientific notation, leading-dot, Unicode minus, commas, inverted negative bounds, and None bounds
    sci_item = {
        "category": "lab test",
        "output_type": "decimal",
        "patient_note": "n",
        "question": "q",
        "ground_truth": "0.0015",
        "lower_limit": "0.0014",
        "upper_limit": "0.0016",
    }
    assert grade_medcalc_prediction('{"answer": "1.5e-3"}', sci_item)[:2] == (True, True)
    half_item = {**sci_item, "ground_truth": "0.5", "lower_limit": None, "upper_limit": None}
    assert grade_medcalc_prediction('{"answer": ".5"}', half_item)[:2] == (True, True)
    neg_item = {**int_item, "ground_truth": "-2", "lower_limit": "-1", "upper_limit": "-3"}
    assert grade_medcalc_prediction('{"answer": "\u22122"}', neg_item)[:2] == (True, True)
    big_item = {**dec_item, "ground_truth": "1234.5", "lower_limit": "1200", "upper_limit": "1260"}
    assert grade_medcalc_prediction('{"answer": "FIB-4: 1,234.5"}', big_item)[:2] == (True, True)
    assert grade_medcalc_prediction('{"answer": "1e400"}', dec_item)[:2] == (False, False)
    # Prose braces before JSON object & non-scraping when JSON answer itself is invalid
    assert grade_medcalc_prediction('Formula {x}+{y}. {"answer": 4, "brief_steps": "not 9"}', int_item)[:2] == (True, True)
    assert grade_medcalc_prediction('{"answer": "N/A", "brief_steps": "score 4"}', int_item)[:2] == (False, False)
    # Dates: ISO, month-name with period/comma, free-form last-match over input LMP, invalid first date skipped
    assert grade_medcalc_prediction('{"answer": "2014-09-11"}', date_item)[:2] == (True, True)
    assert grade_medcalc_prediction('{"answer": "Sep. 11, 2014."}', date_item)[:2] == (True, True)
    assert grade_medcalc_prediction('{"answer": "11 Sep, 2014"}', date_item)[:2] == (True, True)
    assert grade_medcalc_prediction("LMP was 12/05/2013; adding 280 days gives EDD 09/11/2014.", date_item)[:2] == (True, True)
    assert grade_medcalc_prediction("Bad 25/12/2014 then valid 09/11/2014", date_item)[:2] == (True, True)
    assert grade_medcalc_prediction('{"answer": "N/A", "brief_steps": "09/11/2014"}', date_item)[:2] == (False, False)
    # Gestational age: tuple, JSON list, ", and", "+", shorthand "0w 6d", free-form last-match, 0w 0d
    assert grade_medcalc_prediction('{"answer": "0 weeks, 6 days"}', ga_item)[:2] == (True, True)
    assert grade_medcalc_prediction('{"answer": ["0 weeks", "6 days"]}', ga_item)[:2] == (True, True)
    assert grade_medcalc_prediction('{"answer": "0 weeks, and 6 days"}', ga_item)[:2] == (True, True)
    assert grade_medcalc_prediction('{"answer": "0 weeks + 6 days"}', ga_item)[:2] == (True, True)
    assert grade_medcalc_prediction('{"answer": "0w 6d"}', ga_item)[:2] == (True, True)
    assert grade_medcalc_prediction('{"answer": "6 days"}', ga_item)[:2] == (True, True)
    assert grade_medcalc_prediction("Full term is 40 weeks; current GA is 0 weeks, 6 days.", ga_item)[:2] == (True, True)
    ga_zero = {**ga_item, "ground_truth": "('0 weeks', '0 days')"}
    assert grade_medcalc_prediction('{"answer": "0 weeks, 0 days", "brief_steps": "not 5 weeks"}', ga_zero)[:2] == (True, True)
    assert grade_medcalc_prediction("", dec_item)[:2] == (False, False)

    by_question = {
        "CrCl?": '{"answer": 25.24}',
        "CHA2DS2-VASc?": '{"answer": 4}',
        "EDD?": '{"answer": "09/11/2014"}',
        "Gestational age?": '{"answer": "0 weeks, 6 days"}',
    }

    def _mock_mc(messages: list[dict[str, Any]], **_: Any) -> ChatMessageResponse:
        user_text = messages[-1]["content"]
        for q, ans in by_question.items():
            if q in user_text:
                return ChatMessageResponse(content=ans)
        return ChatMessageResponse(content="")

    res = evaluate_medcalc_verified(
        _ScriptedClient(_mock_mc),
        [dec_item, int_item, date_item, ga_item],
        concurrency=2,
    )
    assert res["accuracy"] == 1.0
    assert res["parse_rate"] == 1.0
    assert res["nonempty_rate"] == 1.0
    assert res["count"] == 4
    assert res["by_output_type"]["decimal"]["accuracy"] == 1.0
    assert res["by_output_type"]["integer"]["accuracy"] == 1.0
    assert res["by_output_type"]["date"]["accuracy"] == 1.0


def test_resolve_attn_implementation_audio_fallback() -> None:
    from types import SimpleNamespace

    cfg_26b = SimpleNamespace(model_type="gemma4", vision_config={"hidden_size": 768})
    cfg_e4b = SimpleNamespace(model_type="gemma4", audio_config={"hidden_size": 1024})
    cfg_empty_audio = SimpleNamespace(model_type="gemma4", audio_config=None)

    assert resolve_attn_implementation(cfg_26b, "sdpa") == "sdpa"
    assert resolve_attn_implementation(cfg_empty_audio, "sdpa") == "sdpa"
    assert resolve_attn_implementation(cfg_e4b, "sdpa") == "eager"
    assert resolve_attn_implementation(cfg_e4b, "flash_attention_2") == "flash_attention_2"
    assert resolve_attn_implementation(cfg_26b, "eager") == "eager"
