"""The context: a file the model edits. The Context alone, then the whole kernel,
with edits by commands, and a mock server that rejects what it is told to."""

import json
import shlex
import sys

import pytest

from akern.context import CUT, Context
from akern.events import Continue, Message, Text, ToolResult, ToolUse, assistant, user
from akern.providers import ProviderError
from akern.session import Session
from conftest import call, events, text, until
from test_openai import server  # noqa: F401 (a fixture)


def says(words: str):
    return user(Text(text=words))


def words(messages) -> list[str]:
    return ["".join(b.text for b in m.content if hasattr(b, "text")) for m in messages]


@pytest.fixture
def context(tmp_path):
    return Context(Session(tmp_path / "s"))


def test_edit_is_what_is_sent(context):
    context.add(says("secret"))
    assert words(context.take()) == ["secret"]
    context.accepted()
    # as by hand: content a plain string, no newline at the end, a blank line
    context.path.write_text('\n{"role":"user","content":"a summary"}')
    context.add(assistant(Text(text="ok")))
    context.add(says("next"))
    assert words(context.take()) == ["a summary", "ok", "next"]
    assert len(context.path.read_text().split("\n")) == 5, "a line each, as they were"


def test_gone_is_forgotten(context):
    context.add(says("old"))
    context.take()
    context.path.unlink()
    context.add(says("new"))
    assert words(context.take()) == ["new"]


def test_a_slow_edit_never_hides_a_message(context):
    """A command reads the file; a turn starts; then it writes what it read. What
    came in between was sent, and what comes next is too."""
    context.add(says("one"))
    context.take()
    held = context.path.read_text()
    context.add(says("two"))
    assert words(context.take()) == ["one", "two"]
    context.add(says("three"))
    context.path.write_text(held)
    assert words(context.take()) == ["one", "three"]


@pytest.mark.parametrize("bad", ['{"role":"user"', '{"role":"robot","content":"x"}', '{"role":"user"}', "[]", "\x80"])
def test_unreadable(context, bad):
    context.add(says("one"))
    context.take()
    context.accepted()
    context.path.write_bytes(bad.encode("latin-1"))
    context.add(says("two"))
    with pytest.raises(ProviderError, match="^context.jsonl, line 1: ") as e:
        context.take()
    assert e.value.rejected and context.back()
    assert context.rejected.read_bytes().startswith(bad.encode("latin-1"))
    assert words(context.take()) == ["one", "two"]


def test_back_cuts_what_came_since(context):
    context.add(says("one " + "x" * 5000))
    context.take()
    context.accepted()
    context.add(assistant(ToolUse(id="t", name="shell", input={"command": "cat big"})))
    context.add(user(ToolResult(tool_use_id="t", content=[Text(text="y" * 5000)]), Text(text="and this?")))
    context.take()
    assert context.back()
    one, asked, answer = context.take()
    assert words([one]) == ["one " + "x" * 5000], "what was accepted before is as it was"
    assert asked.tool_uses[0].id == answer.content[0].tool_use_id == "t"
    assert answer.content[0].text.startswith("y" * CUT + "\n[cut: 5000 characters, all of them in ")
    assert str(context.session.output("t")) in answer.content[0].text, "it says where the call's output is"
    assert answer.content[1].text == "and this?"
    assert "y" * 5000 in context.rejected.read_text()
    assert not context.back(), "there is nothing more to go back to"
    assert words(context.take())[2].endswith("and this?"), "and nothing is lost by asking"


def test_first_rejected(context):
    context.add(says("one"))
    context.take()
    assert not context.back(), "nothing to go back to, and nothing to cut"


def test_resume(tmp_path):
    session = Session(tmp_path / "s")
    one, two, three = [Message(source="inbox", run=1, message=says(w)) for w in ("one\u2028\u0085", "two", "three")]
    session.path.write_text("".join(e.dump() + "\n" for e in [one, Continue(), two, Continue(), three]))
    # without the file, all of the session; with it, that, and what no turn has added yet
    assert words(Context(Session(session.path)).take()) == ["one\u2028\u0085", "two", "three"]
    session.context.write_text(says("one and two").dump() + "\n")
    context = Context(Session(session.path))
    assert words(context.take()) == ["one and two", "three"]
    # rejected before any was accepted: every message of the session
    assert context.back() and words(context.take()) == ["one\u2028\u0085", "two", "three"]
    # an empty file is empty: the model may forget everything
    session.context.write_text("")
    assert words(Context(Session(session.path)).take()) == ["three"]


def request(bot) -> list[str]:
    [body] = events(bot.session.parent / "s.d/request.json") or [{"messages": [{"content": ""}]}]
    return [text(m["content"]) for m in body["messages"]]


def test_kernel_edit(akern, tmp_path):
    """A command edits it, and that is sent next; resumed too. The session keeps all."""
    bot = akern()
    bot.type("secret")
    bot.wait_for(lambda e: e["type"] == "run_end")
    bot.type(call(command=f"sed -i 1s/secret/pruned/ {shlex.quote(str(tmp_path / 's.d/context.jsonl'))}"))
    bot.wait_for(lambda e: e["type"] == "run_end" and e["run"] == 2)
    bot.finish()
    assert request(bot)[0] == "pruned"
    bot = akern()
    bot.type("hi")
    bot.finish()
    asked = request(bot)
    assert asked[0] == "pruned" and asked[-2:] == ["The tool said: [exit 0] ", "hi"]
    assert text(bot.of("message")[0]["message"]["content"]) == "secret"


def test_kernel_edit_in_a_job(akern, tmp_path):
    """Steered while a slow edit runs: the message goes in at once, and is sent. The
    edit then writes over it: the prompt says so, and the kernel goes on."""
    bot = akern()
    bot.type("first")
    bot.wait_for(lambda e: e["type"] == "run_end")
    path = tmp_path / "s.d/context.jsonl"
    slow = f"import pathlib,time; p=pathlib.Path({str(path)!r}); s=p.read_text(); time.sleep(2); p.write_text(s)"
    bot.type(call(command=shlex.join([sys.executable, "-c", slow])))
    bot.wait_for(lambda e: e["type"] == "tool_start")
    bot.type("steer")
    until(lambda: request(bot)[-1].endswith("steer"), 5, "the message was not sent")
    assert not bot.of("block"), "the message waited for the edit"
    bot.wait_for(lambda e: e["type"] == "message" and "has ended] [exit 0]" in json.dumps(e))
    bot.finish()
    assert not bot.of("error") and not bot.of("reverted")
    assert "steer" not in "".join(request(bot)) and request(bot)[0] == "first"


def test_kernel_rejected(akern, server, tmp_path):  # noqa: F811
    """The server rejects it: it goes back, the model hears why, and the run goes on."""
    bot = akern(AKERN_PROVIDER="openai", AKERN_MODEL="m", OPENAI_API_KEY="k", OPENAI_BASE_URL=f"{server}/picky")
    bot.type("hi")
    bot.wait_for(lambda e: e["type"] == "run_end")
    (tmp_path / "s.d/context.jsonl").write_text('{"role":"user","content":"BAD"}\n')
    bot.type("still there?")
    bot.wait_for(lambda e: e["type"] == "run_end" and e["run"] == 2)
    hi, hello, asked, told = request(bot)
    assert [hi, hello, asked] == ["hi", "Hello", "still there?"]
    assert told.startswith("[your context was rejected: openai: BAD is not allowed. It is back")
    # more than fits: what is long is cut, and in the file it names
    bot.type("z" * 50_000)
    bot.wait_for(lambda e: e["type"] == "run_end" and e["run"] == 3)
    assert request(bot)[5].startswith("z" * CUT + "\n[cut: 50000 characters")
    bot.finish()
    assert [r["reason"] for r in bot.of("run_end")] == ["done"] * 3
    assert [t["stop"] for t in bot.of("turn_end")] == ["end_turn", "error", "end_turn", "error", "end_turn"]


def test_kernel_provider_down(akern, tmp_path):
    """A failure that is not the context's: it stays as it is, and so does what was typed."""
    bot = akern(AKERN_PROVIDER="openai", AKERN_MODEL="m", OPENAI_API_KEY="k", OPENAI_BASE_URL="http://127.0.0.1:1")
    bot.type("are you up?")
    bot.wait_for(lambda e: e["type"] == "run_end" and e["reason"] == "error")
    bot.finish()
    assert not bot.of("reverted") and len(bot.of("turn_end")) == 1
    bot = akern()  # echo: up again
    bot.type("now?")
    bot.finish()
    assert request(bot) == ["are you up?", "now?"]
