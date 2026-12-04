"""Chat & tool-calling clients for OpenClinician evaluation.

Provides:
1. ``OpenAICompatibleClient``: Zero-dependency stdlib HTTP client for vLLM, Baseten, Nebius, OpenRouter.
2. ``HuggingFaceLocalClient``: Self-contained local ``transformers`` + optional ``peft`` client (using
   ``attn_implementation="sdpa"`` and Halo's pinned Gemma 4 chat template) so ``finetune.eval_command``
   runs directly inside Halo's public training image with NO pre-started vLLM server.
"""

from __future__ import annotations

import copy
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_GEMMA4_TEMPLATE = (
    Path(__file__).resolve().parents[3] / "jinja-templates" / "gemma4" / "gemma4-reasoning-effort.jinja"
)

_GEMMA4_TOOL_CALL_RE = re.compile(
    r"<\|tool_call>call:([A-Za-z_][A-Za-z0-9_]*)\{(.*?)\}<tool_call\|>",
    flags=re.DOTALL,
)
_GEMMA4_THOUGHT_RE = re.compile(r"<\|channel>thought\b.*?<channel\|>", flags=re.DOTALL)
_GEMMA4_UNCLOSED_THOUGHT_RE = re.compile(r"<\|channel>thought\b.*$", flags=re.DOTALL)
_GEMMA4_STR_DELIM = '<|"|>'


@dataclass
class ChatMessageResponse:
    content: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    finish_reason: str = "stop"
    prompt_tokens: int = 0
    completion_tokens: int = 0
    raw: dict[str, Any] = field(default_factory=dict)


def prepare_messages_for_gemma4_template(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deserialize ``tool_calls[].function.arguments`` strings into dicts for Gemma 4's Jinja template.

    ``jinja-templates/gemma4/gemma4-reasoning-effort.jinja`` raises an exception if a tool call's
    ``arguments`` field is a JSON string rather than a Python mapping.
    """
    prepared: list[dict[str, Any]] = []
    for msg in messages:
        clone = copy.deepcopy(msg)
        tcs = clone.get("tool_calls")
        if isinstance(tcs, list):
            for tc in tcs:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function")
                if not isinstance(fn, dict):
                    continue
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        parsed = json.loads(args) if args.strip() else {}
                        fn["arguments"] = parsed if isinstance(parsed, dict) else {"value": parsed}
                    except json.JSONDecodeError:
                        fn["arguments"] = {"raw": args}
                elif args is None:
                    fn["arguments"] = {}
        prepared.append(clone)
    return prepared


def _parse_gemma4_value(text: str, pos: int) -> tuple[Any, int]:
    """Recursive-descent parser for Gemma 4 ``format_argument`` values."""
    n = len(text)
    while pos < n and text[pos].isspace():
        pos += 1
    if pos >= n:
        return None, pos

    # Gemma 4 quoted string: <|"|>...<|"|>
    if text.startswith(_GEMMA4_STR_DELIM, pos):
        start = pos + len(_GEMMA4_STR_DELIM)
        end = text.find(_GEMMA4_STR_DELIM, start)
        if end == -1:
            return text[start:], n
        return text[start:end], end + len(_GEMMA4_STR_DELIM)

    # Standard JSON double-quoted string fallback
    if text[pos] == '"':
        dec = json.JSONDecoder()
        val, next_pos = dec.raw_decode(text, pos)
        return val, next_pos

    # Nested dict
    if text[pos] == "{":
        pos += 1
        obj: dict[str, Any] = {}
        while pos < n:
            while pos < n and text[pos] in " \t\r\n,":
                pos += 1
            if pos >= n or text[pos] == "}":
                pos = min(n, pos + 1)
                break
            key, pos = _parse_gemma4_key(text, pos)
            while pos < n and text[pos].isspace():
                pos += 1
            if pos < n and text[pos] == ":":
                pos += 1
            val, pos = _parse_gemma4_value(text, pos)
            obj[key] = val
        return obj, pos

    # Array
    if text[pos] == "[":
        pos += 1
        arr: list[Any] = []
        while pos < n:
            while pos < n and text[pos] in " \t\r\n,":
                pos += 1
            if pos >= n or text[pos] == "]":
                pos = min(n, pos + 1)
                break
            val, pos = _parse_gemma4_value(text, pos)
            arr.append(val)
        return arr, pos

    # Primitive (null / true / false / int / float / bare string)
    start = pos
    while pos < n and text[pos] not in ",}]":
        pos += 1
    tok = text[start:pos].strip()
    low = tok.lower()
    if low == "null":
        return None, pos
    if low == "true":
        return True, pos
    if low == "false":
        return False, pos
    try:
        return int(tok), pos
    except ValueError:
        pass
    try:
        return float(tok), pos
    except ValueError:
        return tok, pos


def _parse_gemma4_key(text: str, pos: int) -> tuple[str, int]:
    n = len(text)
    while pos < n and text[pos].isspace():
        pos += 1
    if text.startswith(_GEMMA4_STR_DELIM, pos):
        val, pos = _parse_gemma4_value(text, pos)
        return str(val), pos
    if pos < n and text[pos] == '"':
        val, pos = _parse_gemma4_value(text, pos)
        return str(val), pos
    start = pos
    while pos < n and text[pos] not in ":,}":
        pos += 1
    return text[start:pos].strip(), pos


def parse_gemma4_args(arg_body: str) -> dict[str, Any]:
    """Parse Gemma 4 tool-call arguments (``key:<|"|>val<|"|>,...`` or JSON object body) into a dict."""
    stripped = arg_body.strip()
    if not stripped:
        return {}
    # Fast path if the model emitted pure JSON keys/values inside `{...}`
    if _GEMMA4_STR_DELIM not in stripped:
        try:
            loaded = json.loads("{" + stripped + "}")
            if isinstance(loaded, dict):
                return loaded
        except json.JSONDecodeError:
            pass
    parsed, _ = _parse_gemma4_value("{" + stripped + "}", 0)
    return parsed if isinstance(parsed, dict) else {}


def parse_gemma4_generation(
    raw_text: str,
    *,
    call_id_prefix: str = "hf_call",
    thought_open_in_prompt: bool = False,
) -> tuple[str, list[dict[str, Any]]]:
    """Strip Gemma 4 thought channels and extract native ``<|tool_call>`` calls into OpenAI format."""
    if not raw_text:
        return "", []

    # When the chat template already opened `<|channel>thought\n` in the prompt (Turn 2+ after tool_response),
    # prepend the opening tag so closed and unclosed thought blocks are stripped identically to Turn 1.
    text = (
        f"<|channel>thought\n{raw_text}"
        if thought_open_in_prompt and not raw_text.lstrip().startswith("<|channel>thought")
        else raw_text
    )
    # Remove closed thinking blocks first; if an unclosed thought channel remains (length cutoff), drop it.
    without_thought = _GEMMA4_THOUGHT_RE.sub("", text)
    without_thought = _GEMMA4_UNCLOSED_THOUGHT_RE.sub("", without_thought)

    tool_calls: list[dict[str, Any]] = []
    for idx, match in enumerate(_GEMMA4_TOOL_CALL_RE.finditer(without_thought)):
        name = match.group(1)
        args = parse_gemma4_args(match.group(2))
        tool_calls.append(
            {
                "id": f"{call_id_prefix}_{idx}",
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(args, ensure_ascii=False),
                },
            }
        )

    visible = _GEMMA4_TOOL_CALL_RE.sub("", without_thought)
    visible = (
        visible.replace("<|tool_response>", "")
        .replace("<turn|>", "")
        .replace("<eos>", "")
        .strip()
    )
    return visible, tool_calls


def resolve_gemma4_eos_token_ids(tokenizer: Any, model: Any = None) -> list[int]:
    """Union EOS stop IDs from generation_config, tokenizer, ``<turn|>``, and ``<|tool_response>``.

    Critical for Gemma 4: ``generation_config.json`` lists ``<|tool_response>`` beside ``<eos>``
    and ``<turn|>`` so ``generate()`` stops immediately after a tool call instead of hallucinating
    its own tool responses.
    """
    eos_ids: list[int] = []

    def _add(raw: Any) -> None:
        if isinstance(raw, int) and raw >= 0 and raw not in eos_ids:
            eos_ids.append(raw)
        elif isinstance(raw, (list, tuple)):
            for x in raw:
                if isinstance(x, int) and x >= 0 and x not in eos_ids:
                    eos_ids.append(x)

    gen_cfg = getattr(model, "generation_config", None) if model is not None else None
    if gen_cfg is not None:
        _add(getattr(gen_cfg, "eos_token_id", None))
    _add(getattr(tokenizer, "eos_token_id", None))

    unk_id = getattr(tokenizer, "unk_token_id", None)
    convert_fn = getattr(tokenizer, "convert_tokens_to_ids", None)
    if callable(convert_fn):
        for tok in ("<turn|>", "<|tool_response>"):
            tid = convert_fn(tok)
            if isinstance(tid, int) and tid >= 0 and tid != unk_id:
                _add(tid)
    return eos_ids


def resolve_gemma4_reasoning_end_token_id(tokenizer: Any, marker: str = "<channel|>") -> int | None:
    """Resolve Gemma 4's reasoning-end token ID (``<channel|>``) if present as a single known token."""
    unk_id = getattr(tokenizer, "unk_token_id", None)
    convert_fn = getattr(tokenizer, "convert_tokens_to_ids", None)
    if callable(convert_fn):
        tid = convert_fn(marker)
        if isinstance(tid, int) and tid >= 0 and tid != unk_id:
            return tid
    return None


def effective_thinking_token_budget(thinking_token_budget: int | None, max_tokens: int) -> int | None:
    """Clamp a thinking-token budget so at least 512 answer tokens remain inside ``max_tokens``."""
    if thinking_token_budget is None or int(thinking_token_budget) <= 0:
        return None
    if int(max_tokens) <= 256:
        return None
    return min(int(thinking_token_budget), max(128, int(max_tokens) - 512))


class ThinkingBudgetLogitsProcessor:
    """Force Gemma 4's ``<channel|>`` close token once thinking hits ``max_thinking_tokens``.

    Provides local ``transformers.generate()`` parity with vLLM Model Runner V2's
    ``thinking_token_budget`` request field so hard reasoning items cannot exhaust ``max_tokens``
    inside an unclosed ``<|channel>thought`` block and return empty visible content.
    """

    def __init__(
        self,
        prompt_len: int,
        max_thinking_tokens: int,
        reasoning_end_token_id: int,
        *,
        thought_open_in_prompt: bool = True,
        reasoning_start_token_id: int | None = None,
    ) -> None:
        self.prompt_len = int(prompt_len)
        self.max_thinking_tokens = int(max_thinking_tokens)
        self.reasoning_end_token_id = int(reasoning_end_token_id)
        self.thought_open_in_prompt = bool(thought_open_in_prompt)
        self.reasoning_start_token_id = reasoning_start_token_id

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        batch_size = int(scores.shape[0])
        for b in range(batch_size):
            gen = input_ids[b, self.prompt_len :]
            if int(gen.shape[0]) < self.max_thinking_tokens:
                continue
            if not self.thought_open_in_prompt:
                if self.reasoning_start_token_id is None or not bool((gen == self.reasoning_start_token_id).any()):
                    continue
            if bool((gen == self.reasoning_end_token_id).any()):
                continue
            scores[b, :] = float("-inf")
            scores[b, self.reasoning_end_token_id] = 0.0
        return scores


class OpenAICompatibleClient:
    """Minimal stdlib HTTP client for OpenAI-compatible ``/v1/chat/completions`` endpoints."""

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: str | None = None,
        timeout: float = 180.0,
        max_retries: int = 3,
        thinking_token_budget: int | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        if not self.base_url.endswith("/v1"):
            self.base_url = f"{self.base_url}/v1"
        self.model = model
        self.api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "EMPTY")
        self.timeout = timeout
        self.max_retries = max_retries
        self.thinking_token_budget = thinking_token_budget

    def build_chat_payload(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 4608,
        seed: int | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if seed is not None:
            payload["seed"] = int(seed)
        eff_budget = effective_thinking_token_budget(self.thinking_token_budget, max_tokens)
        if eff_budget is not None:
            payload["thinking_token_budget"] = eff_budget
        if extra_body:
            payload.update(extra_body)
        return payload

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 4608,
        seed: int | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> ChatMessageResponse:
        payload = self.build_chat_payload(
            messages,
            tools=tools,
            temperature=temperature,
            max_tokens=max_tokens,
            seed=seed,
            extra_body=extra_body,
        )

        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key or 'EMPTY'}",
        }
        url = f"{self.base_url}/chat/completions"

        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                choice = (data.get("choices") or [{}])[0]
                msg = choice.get("message") or {}
                usage = data.get("usage") or {}
                return ChatMessageResponse(
                    content=str(msg.get("content") or ""),
                    tool_calls=list(msg.get("tool_calls") or []),
                    finish_reason=str(choice.get("finish_reason") or "stop"),
                    prompt_tokens=int(usage.get("prompt_tokens") or 0),
                    completion_tokens=int(usage.get("completion_tokens") or 0),
                    raw=data,
                )
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                last_err = exc
                if isinstance(exc, urllib.error.HTTPError) and exc.code in (400, 401, 403, 404):
                    raise
                if attempt < self.max_retries:
                    time.sleep(min(8.0, 1.5**attempt))
        raise RuntimeError(f"Chat completion failed after {self.max_retries + 1} attempts: {last_err}")


def resolve_attn_implementation(model_cfg: Any, requested: str = "sdpa") -> str:
    """Fall back to ``eager`` attention when a checkpoint declares an audio tower (e.g., Gemma 4 E4B).

    Under ``transformers`` 5.x, ``Gemma4AudioModel`` raises ``ValueError`` if loaded with ``sdpa``;
    preserving ``sdpa`` for text/vision-only Gemma 4 26B-A4B keeps Halo's wide-head SDPA fast path.
    """
    if requested == "sdpa" and bool(getattr(model_cfg, "audio_config", None)):
        return "eager"
    return requested


class HuggingFaceLocalClient:
    """Self-contained local ``transformers`` + optional ``peft`` inference client for Halo's training image.

    Requires NO external vLLM process or API keys. Uses ``attn_implementation="sdpa"`` by default (required for
    Gemma 4 26B-A4B ``global_head_dim=512``, automatically falling back to ``"eager"`` for checkpoints with
    ``audio_config`` such as Gemma 4 E4B) and parses native Gemma 4 thought channels and tool calls.
    """

    def __init__(
        self,
        model: str,
        *,
        adapter: str | None = None,
        chat_template_path: Path | None = None,
        device_map: str = "auto",
        attn_implementation: str = "sdpa",
        thinking_token_budget: int | None = None,
    ) -> None:
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList

        self._torch = torch
        self._LogitsProcessorList = LogitsProcessorList
        self._lock = threading.Lock()
        self._call_counter = 0
        self.model_name = model
        self.adapter = adapter
        self.thinking_token_budget = thinking_token_budget

        # Apply Halo 1.3.0 wide-head SDPA patch (Gemma 4 global_head_dim=512) when running inside Halo.
        try:
            from halo.models.attention.backend_setup import patch_sdpa_for_wide_heads

            patch_sdpa_for_wide_heads()
        except ImportError:
            pass

        self.tokenizer = AutoTokenizer.from_pretrained(model)
        tpl_path = chat_template_path or (DEFAULT_GEMMA4_TEMPLATE if DEFAULT_GEMMA4_TEMPLATE.exists() else None)
        if tpl_path is not None and Path(tpl_path).exists():
            self.tokenizer.chat_template = Path(tpl_path).read_text(encoding="utf-8")

        model_cfg = AutoConfig.from_pretrained(model)
        try:
            from halo.model_loading.model_preparation import resolve_auto_model_class

            model_cls = resolve_auto_model_class(model_cfg, text_only=False)
        except ImportError:
            try:
                from transformers import AutoModelForImageTextToText
                from transformers.models.auto.modeling_auto import MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES

                model_cls = (
                    AutoModelForImageTextToText
                    if getattr(model_cfg, "model_type", None) in MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES
                    else AutoModelForCausalLM
                )
            except ImportError:
                model_cls = AutoModelForCausalLM

        effective_attn = resolve_attn_implementation(model_cfg, attn_implementation)
        self.attn_implementation = effective_attn
        base_model = model_cls.from_pretrained(
            model,
            torch_dtype=torch.bfloat16,
            device_map=device_map,
            attn_implementation=effective_attn,
        )
        # Repair transformers 5 meta-init non-persistent buffers (embed_scale, RoPE inv_freq) when inside Halo.
        try:
            from halo.model_loading.finalization import finalize_loaded_model

            finalize_loaded_model(base_model)
        except ImportError:
            pass

        if adapter:
            from peft import PeftModel

            base_model = PeftModel.from_pretrained(base_model, adapter)
        self.model = base_model.eval()

        eos_ids = resolve_gemma4_eos_token_ids(self.tokenizer, self.model)
        self._eos_token_id: list[int] | None = eos_ids if eos_ids else None
        self._reasoning_end_token_id = resolve_gemma4_reasoning_end_token_id(self.tokenizer, "<channel|>")
        self._reasoning_start_token_id = resolve_gemma4_reasoning_end_token_id(self.tokenizer, "<|channel>")

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 4608,
        seed: int | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> ChatMessageResponse:
        req_budget = self.thinking_token_budget
        if isinstance(extra_body, dict) and "thinking_token_budget" in extra_body:
            req_budget = extra_body["thinking_token_budget"]
        prepared = prepare_messages_for_gemma4_template(messages)
        prompt_text = self.tokenizer.apply_chat_template(
            prepared,
            tools=tools or None,
            tokenize=False,
            add_generation_prompt=True,
        )
        thought_open_in_prompt = prompt_text.rfind("<|channel>thought") > prompt_text.rfind("<channel|>")
        with self._lock:
            self._call_counter += 1
            call_prefix = f"hf_call_{self._call_counter}"
            inputs = self.tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False)
            device = next(self.model.parameters()).device
            inputs = {k: v.to(device) for k, v in inputs.items()}
            prompt_len = int(inputs["input_ids"].shape[1])

            if seed is not None:
                self._torch.manual_seed(int(seed))
                if self._torch.cuda.is_available():
                    self._torch.cuda.manual_seed_all(int(seed))

            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": int(max_tokens),
                "do_sample": bool(temperature and temperature > 0.0),
                "pad_token_id": self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            }
            if self._eos_token_id is not None:
                gen_kwargs["eos_token_id"] = self._eos_token_id
            if gen_kwargs["do_sample"]:
                gen_kwargs["temperature"] = float(temperature)
            eff_budget = effective_thinking_token_budget(req_budget, max_tokens)
            if eff_budget is not None and self._reasoning_end_token_id is not None:
                gen_kwargs["logits_processor"] = self._LogitsProcessorList(
                    [
                        ThinkingBudgetLogitsProcessor(
                            prompt_len=prompt_len,
                            max_thinking_tokens=eff_budget,
                            reasoning_end_token_id=self._reasoning_end_token_id,
                            thought_open_in_prompt=thought_open_in_prompt,
                            reasoning_start_token_id=self._reasoning_start_token_id,
                        )
                    ]
                )

            with self._torch.inference_mode():
                output_ids = self.model.generate(**inputs, **gen_kwargs)

            new_ids = output_ids[0][prompt_len:]
            comp_tokens = int(new_ids.shape[0])
            raw_text = self.tokenizer.decode(new_ids, skip_special_tokens=False)

        content, tool_calls = parse_gemma4_generation(
            raw_text,
            call_id_prefix=call_prefix,
            thought_open_in_prompt=thought_open_in_prompt,
        )
        hit_eos = bool(
            self._eos_token_id is not None
            and comp_tokens > 0
            and int(new_ids[-1].item()) in (self._eos_token_id if isinstance(self._eos_token_id, list) else [self._eos_token_id])
        )
        finish_reason = "length" if (comp_tokens >= max_tokens and not hit_eos) else "stop"
        return ChatMessageResponse(
            content=content,
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            prompt_tokens=prompt_len,
            completion_tokens=comp_tokens,
            raw={"raw_decoded": raw_text},
        )
