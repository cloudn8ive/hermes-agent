"""/context, /usage and /status in a local chat reopened after its last viewer closed it.

Closing evicts the agent and the reopen rebuilds the routing entry with no prompt count, so /context and /usage
counted only the visible chat text and /status said 0, although the provider's count was still on the session row.
"""
import re
from types import SimpleNamespace

import pytest
import pytest_asyncio

from agent.compaction.context_accounting import capture_usage_anchor
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.base import MessageEvent
from gateway.run import GatewayRunner
from gateway.session import SessionSource
from gateway.session_authority import initialize_session_authority
from gateway.session_controls import AuthorityConnection
from gateway.session_transcript import TranscriptReadError
from persistence.workers.vocabulary import USAGE_ANCHOR_MODEL_CONFIG_KEY
from tests.fakes.fake_llm_provider import FakeLLMServer, Text
from tests.fixtures.storage_read import session_row, transcript_rows
from tests.fixtures.storage_seed import seed_messages
from tests.waiting import async_wait_until

PRICED = 64_000
# In memory again, but its first call has not returned: no prompt count of its own yet.
IDLE_AGENT = SimpleNamespace(
    model="fake-model", provider="custom", base_url="", api_key="", session_api_calls=0, session_total_tokens=0,
    context_compressor=SimpleNamespace(last_prompt_tokens=0, context_length=200_000, threshold_tokens=160_000,
                                       threshold_percent=0.8, compression_count=0))


def _exchange(i):
    return ({"role": "user", "content": f"question {i}"},
            {"role": "assistant", "content": f"looking {i}", "tool_calls": [
                {"id": f"c{i}", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": f"c{i}", "name": "read_file", "content": "tool output " * 400},
            {"role": "assistant", "content": f"answer {i}"})


@pytest_asyncio.fixture
async def reopened(tmp_path, monkeypatch, request):
    """``(runner, sid, call)`` for a two-exchange chat priced at ``PRICED``, closed by its viewer and reopened.
    With a parameter, the chat also holds the bookkeeping row a chat app's first turn stores and the model never sees."""
    first_turn_meta = [{"role": "session_meta", "content": ""}] if getattr(request, "param", False) else []
    (tmp_path / "config.yaml").write_text(
        'model: {default: fake-model, provider: custom, base_url: "http://127.0.0.1:9/v1", context_length: 200000}\n',
        encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("gateway.run._hermes_home", tmp_path)
    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "sessions"))
    authority = await initialize_session_authority(runner, profile_id=str(tmp_path), instance_id="owner")
    db = runner.session_store.persistence
    viewer = AuthorityConnection(authority, object(), {"user_id": "human"})

    async def call(method, **params):
        reply = await viewer.dispatch({"id": 1, "method": method, "params": params})
        assert "result" in reply, reply
        return reply["result"]

    created = await call("session.create", request_id="chat", source="desktop", cwd=str(tmp_path))
    sid = created["session_id"]
    seed_messages(db, sid, *_exchange(0), *first_turn_meta, *_exchange(1))
    # What a finished turn leaves behind: the priced request on the row, its prompt count on the routing entry.
    stored = runner.session_store.load_transcript(sid)
    history = [m for m in stored if m["role"] != "session_meta"]
    assert len(stored) - len(history) == len(first_turn_meta)
    db.sessions.patch_model_config(sid, {
        USAGE_ANCHOR_MODEL_CONFIG_KEY: capture_usage_anchor(PRICED, 0, history[:-1])})
    runner.session_store.update_session(authority.sessions[sid].route, last_prompt_tokens=PRICED)
    await call("session.detach", session_id=sid, subscription_id=created["subscription_id"], end_reason="window_close")
    await async_wait_until(lambda: sid not in authority.sessions)
    await call("session.resume", session_id=sid)
    yield runner, sid, call
    await viewer.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("reopened", [False, True], indirect=True, ids=["local", "chat_app"])
@pytest.mark.parametrize("agent", [None, IDLE_AGENT], ids=["no_agent", "agent_without_a_call"])
async def test_reopened_chat_shows_the_stored_count(reopened, monkeypatch, agent):
    _runner, sid, call = reopened
    monkeypatch.setattr(GatewayRunner, "_cached_agent_for", lambda self, key, **_kw: agent)
    for command in ("context", "usage", "status"):
        output = (await call("slash.exec", session_id=sid, command=command))["output"]
        assert "~64,000" in output, command
        if agent and command == "context":
            assert "~96,000" in output  # what is left to the compression threshold is as approximate


@pytest.mark.asyncio
async def test_an_undo_leaves_no_count_from_before_it(reopened, monkeypatch):
    """Also in a chat that was never closed, whose routing entry holds the old count too. The estimate covers the
    prompt and tool results, not just the chat text. An unreadable transcript shows no count at all."""
    runner, sid, call = reopened
    db, route = runner.session_store.persistence, runner.session_authority.sessions[sid].route
    db.sessions.update_system_prompt(sid, "You are Hermes. " * 1000)  # frozen by a first turn: about 4,000 tokens
    runner.session_store.update_session(route, last_prompt_tokens=PRICED)
    row = session_row(db, sid)
    second_question = [r["id"] for r in transcript_rows(db, sid) if r["role"] == "user"][1]
    await call("session.mutate", session_id=sid, request_id="undo", operation="rewind",
               expected_revision=row["runtime_revision"], expected_generation=row["runtime_generation"],
               payload={"target_message_id": second_question})
    for command in ("context", "usage", "status"):
        output = (await call("slash.exec", session_id=sid, command=command))["output"]
        assert re.search(r"~5,\d{3}\b", output) and "64,0" not in output, (command, output)

    def unreadable(*_args, **_kwargs):
        raise TranscriptReadError("unreadable")

    monkeypatch.setattr("gateway.session.SessionStore.load_transcript", unreadable)
    assert " 0 / 200,000 (0%)" in (await call("slash.exec", session_id=sid, command="status"))["output"]


@pytest.mark.asyncio
async def test_chat_app_shows_the_stored_count_after_real_turns(tmp_path, monkeypatch):
    """The gateway itself writes the bookkeeping row and captures the count, over two Telegram turns."""
    with FakeLLMServer([Text("first", prompt_tokens=50_000), Text("second", prompt_tokens=PRICED)]) as server:
        (tmp_path / "config.yaml").write_text(
            f'model: {{default: fake-model, provider: custom, base_url: "{server.base_url}", api_key: k, '
            "context_length: 200000}\n", encoding="utf-8")
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        monkeypatch.setenv("GATEWAY_ALLOW_ALL_USERS", "true")
        monkeypatch.setattr("gateway.run._hermes_home", tmp_path)
        runner = GatewayRunner(GatewayConfig(
            sessions_dir=tmp_path / "sessions", platforms={Platform.TELEGRAM: PlatformConfig(enabled=True, token="t")}))
        source = SessionSource(platform=Platform.TELEGRAM, chat_id="c1", user_id="human", chat_type="dm")
        for i in range(2):
            await runner._handle_message(MessageEvent(text=f"question {i}", source=source, message_id=str(i)))
    # As after a restart: no agent in memory, no count on the routing entry.
    monkeypatch.setattr(GatewayRunner, "_cached_agent_for", lambda self, key, **_kw: None)
    monkeypatch.setattr(GatewayRunner, "_resident_agent_for", lambda self, key, **_kw: None)
    entry = runner.session_store.get_or_create_session(source)
    runner.session_store.update_session(entry.session_key, last_prompt_tokens=0)
    for command in ("context", "usage", "status"):
        output = await getattr(runner, f"_handle_{command}_command")(MessageEvent(text=f"/{command}", source=source))
        assert "~64,0" in output, (command, output)
