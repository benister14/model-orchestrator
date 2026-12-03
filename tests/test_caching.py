"""Prompt caching and the provider's own token counts (2026-12-02).

The ICP reader asks 40-odd questions that start with the same 40 000-character list. The cost was
estimated at 4 tokens a word (about twice the truth) and nothing asked the providers to serve the
repeated start from their cache. Now each call is priced from the provider's usage, cached input at
price.cached_in, and --cache-prefix N marks the shared start."""
import json
from types import SimpleNamespace as NS

import pytest

from orchestrator.adapters.anthropic import AnthropicAdapter
from orchestrator.adapters.base import cache_key, chat_usage, messages_usage, split_prefix, thinking_params
from orchestrator.adapters.mistral import MistralAdapter
from orchestrator.cli import main
from orchestrator.config import load_config
from orchestrator.gate import _estimate_cost


def _chat(text="ok", prompt=1000, out=20, details=None):
    usage = NS(prompt_tokens=prompt, completion_tokens=out, prompt_tokens_details=details)
    return NS(choices=[NS(message=NS(content=text, reasoning_content=""), finish_reason="stop")], usage=usage)


class _Completions:
    def __init__(self, response):
        self.response, self.kwargs = response, None

    def create(self, **kwargs):
        self.kwargs = kwargs
        return self.response


class _Messages(_Completions):
    pass


# ---- usage ---------------------------------------------------------------

def test_chat_usage_reads_cached_tokens_as_object_or_dict():
    assert chat_usage(_chat(prompt=900, out=12, details=NS(cached_tokens=640))) == \
        {"in": 900, "cached": 640, "written": 0, "out": 12}
    assert chat_usage(_chat(details={"cached_tokens": 64}))["cached"] == 64
    assert chat_usage(_chat(details=None))["cached"] == 0


def test_chat_usage_is_none_without_counts():
    assert chat_usage(NS(usage=None)) is None
    assert chat_usage(NS(usage=NS(prompt_tokens=None, completion_tokens=3))) is None


def test_messages_usage_adds_the_cached_parts_back_into_the_prompt():
    msg = NS(usage=NS(input_tokens=50, output_tokens=30, cache_read_input_tokens=9000,
                      cache_creation_input_tokens=0))
    assert messages_usage(msg) == {"in": 9050, "cached": 9000, "written": 0, "out": 30}
    first = NS(usage=NS(input_tokens=50, output_tokens=30, cache_read_input_tokens=None,
                        cache_creation_input_tokens=9000))
    assert messages_usage(first) == {"in": 9050, "cached": 0, "written": 9000, "out": 30}


def test_split_prefix():
    assert split_prefix("abcdef", 0) is None and split_prefix("abcdef", None) is None
    assert split_prefix("abcdef", 4) == ("abcd", "ef")
    assert split_prefix("abcdef", 99) == ("abcdef", "")


# ---- price ---------------------------------------------------------------

def _cfg(**price):
    return {"models": {"m": {"price": price}}}


def test_cost_prices_cached_input_at_its_own_rate():
    task = {"model": "m", "usage": {"in": 10_000, "cached": 9_000, "written": 0, "out": 100}}
    cost = _estimate_cost(task, _cfg(**{"in": 1.50, "out": 7.50, "cached_in": 0.15}))
    assert cost == pytest.approx((1_000 * 1.50 + 9_000 * 0.15 + 100 * 7.50) / 1e6)


def test_cost_prices_a_cache_write_at_its_own_rate():
    task = {"model": "m", "usage": {"in": 10_000, "cached": 0, "written": 9_000, "out": 100}}
    cost = _estimate_cost(task, _cfg(**{"in": 2.0, "out": 10.0, "cached_in": 0.10, "cache_write": 2.50}))
    assert cost == pytest.approx((1_000 * 2.0 + 9_000 * 2.50 + 100 * 10.0) / 1e6)


def test_a_model_without_cache_rates_is_never_priced_lower():
    task = {"model": "m", "usage": {"in": 10_000, "cached": 5_000, "written": 4_000, "out": 0}}
    cost = _estimate_cost(task, _cfg(**{"in": 1.0, "out": 1.0}))
    assert cost == pytest.approx((1_000 * 1.0 + 5_000 * 1.0 + 4_000 * 1.25) / 1e6)


def test_without_usage_the_estimate_stays():
    assert _estimate_cost({"model": "m", "in_tokens": 1000, "out_tokens": 0}, _cfg(**{"in": 2.0, "out": 0})) == \
        pytest.approx(0.002)


def test_roster_cache_rates():
    models = load_config()["models"]
    assert models["mistral-medium-3-5"]["price"]["cached_in"] == 0.15
    assert models["claude-sonnet-5-5"]["price"] == {"in": 2.0, "out": 10.0, "cached_in": 0.10, "cache_write": 2.50}
    assert models["claude-sonnet-5-5"]["roles"] == [] and models["claude-haiku-5-5"]["roles"] == []


# ---- Mistral -------------------------------------------------------------

def _mistral(response):
    comp = _Completions(response)
    a = MistralAdapter()
    a._client = NS(chat=NS(completions=comp))
    return a, comp


def test_mistral_sends_a_cache_key_for_a_shared_prefix_and_keeps_the_prompt_whole():
    a, comp = _mistral(_chat(details=NS(cached_tokens=512)))
    assert a.complete("LIST...question one", "mistral-medium-latest", cache_prefix=7) == "ok"
    assert comp.kwargs["extra_body"] == {"prompt_cache_key": cache_key("LIST...")}
    assert comp.kwargs["messages"][-1]["content"] == "LIST...question one"
    assert a.usage["cached"] == 512


def test_mistral_cache_key_is_the_same_for_the_same_prefix_only():
    assert cache_key("LIST...") == cache_key("LIST...") != cache_key("LIST..,")


def test_mistral_without_a_prefix_sends_no_key():
    a, comp = _mistral(_chat())
    a.complete("p", "mistral-medium-latest")
    assert "extra_body" not in comp.kwargs


# ---- Anthropic -----------------------------------------------------------

def _claude(text="ok", **usage):
    u = {"input_tokens": 10, "output_tokens": 5, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}
    u.update(usage)
    msgs = _Messages(NS(content=[NS(type="text", text=text)], usage=NS(**u)))
    a = AnthropicAdapter()
    a._client = NS(messages=msgs)
    return a, msgs


def test_anthropic_marks_the_shared_prefix_for_the_cache():
    a, msgs = _claude(cache_read_input_tokens=9000)
    assert a.complete("LIST...question one", "claude-sonnet-5-5", cache_prefix=7) == "ok"
    content = msgs.kwargs["messages"][0]["content"]
    assert content == [{"type": "text", "text": "LIST...", "cache_control": {"type": "ephemeral"}},
                       {"type": "text", "text": "question one"}]
    assert a.usage == {"in": 9010, "cached": 9000, "written": 0, "out": 5}


def test_anthropic_whole_prompt_cached_sends_no_empty_block():
    a, msgs = _claude()
    a.complete("LIST", "claude-sonnet-5-5", cache_prefix=4)
    assert msgs.kwargs["messages"][0]["content"] == [
        {"type": "text", "text": "LIST", "cache_control": {"type": "ephemeral"}}]


def test_anthropic_without_a_prefix_sends_plain_text():
    a, msgs = _claude()
    a.complete("p", "claude-haiku-5-5")
    assert msgs.kwargs["messages"][0]["content"] == "p"
    assert "thinking" not in msgs.kwargs and "output_config" not in msgs.kwargs


def test_anthropic_thinking_levels():
    assert thinking_params("anthropic", "off", "claude-sonnet-5-5") == {"thinking": {"type": "between_tools"}}
    assert thinking_params("anthropic", "off", "claude-haiku-5-5") == {"thinking": {"type": "disabled"}}
    assert thinking_params("anthropic", "low", "claude-sonnet-5-5") == {"output_config": {"effort": "low"}}
    a, msgs = _claude()
    a.complete("p", "claude-sonnet-5-5", thinking="low")
    assert msgs.kwargs["output_config"] == {"effort": "low"}


# ---- CLI -----------------------------------------------------------------

def test_cli_refuses_a_prefix_longer_than_the_task(capsys):
    assert main(["route", "short", "--worker", "mistral-medium-3-5", "--cache-prefix", "99", "--dry-run"]) == 1
    assert "outside the task" in capsys.readouterr().err


def test_cli_prices_from_usage_prints_and_logs_the_tokens(monkeypatch, tmp_path, capsys):
    import orchestrator.adapters as adapters
    import orchestrator.runlog as runlog
    monkeypatch.setenv("ORCHESTRATOR_LOG_DIR", str(tmp_path))
    monkeypatch.setattr(runlog, "LOG_DIR", tmp_path)
    monkeypatch.setenv("MISTRAL_API_KEY", "test")
    seen = {}

    class Fake:
        usage = None

        def complete(self, prompt, model, **kw):
            seen.update(kw)
            self.usage = {"in": 10_000, "cached": 9_000, "written": 0, "out": 100}
            return '{"matches": []}'

    monkeypatch.setattr(adapters, "get_adapter", lambda provider: Fake())
    task = "L" * 40 + "question"
    assert main(["route", task, "--sensitive", "--worker", "mistral-medium-3-5", "--cache-prefix", "40"]) == 0
    out = capsys.readouterr().out
    assert seen["cache_prefix"] == 40
    assert "tokens: in 10000 cached 9000 written 0 out 100" in out
    assert "cost:   $0.003600" in out  # 1 000 x 1.50 + 9 000 x 0.15 + 100 x 7.50, per million
    logged = [json.loads(line) for f in tmp_path.glob("*.jsonl") for line in f.read_text().splitlines()]
    route = [e for e in logged if e["event"] == "route"][-1]
    assert route["tokens"] == {"in": 10_000, "cached": 9_000, "written": 0, "out": 100}
    assert route["cost_usd"] == pytest.approx(0.0036)


def test_cli_passes_a_system_instruction(monkeypatch, tmp_path, capsys):
    import orchestrator.adapters as adapters
    import orchestrator.runlog as runlog
    monkeypatch.setattr(runlog, "LOG_DIR", tmp_path)
    monkeypatch.setenv("ORCHESTRATOR_LOG_DIR", str(tmp_path))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    seen = {}

    class Fake:
        usage = None

        def complete(self, prompt, model, **kw):
            seen.update(kw)
            return "{}"

    monkeypatch.setattr(adapters, "get_adapter", lambda provider: Fake())
    assert main(["route", "q", "--sensitive", "--worker", "claude-sonnet-5-5", "--system", "JSON only."]) == 0
    assert seen["system"] == "JSON only."
    assert main(["route", "q", "--sensitive", "--worker", "claude-sonnet-5-5"]) == 0
