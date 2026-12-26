"""The whole kernel, as a person runs it: the echo provider, stdin a pipe."""

import json
import random
import shlex
import signal
import sys
import time

import pytest

from conftest import call, events, gone, group_empty, text, until


def assistant_texts(bot) -> list[str]:
    return [text(e["message"]["content"]) for e in bot.of("message") if e["source"] == "assistant"]


def test_chat(akern):
    bot = akern()
    bot.type("hi")
    bot.wait_for(lambda e: e["type"] == "run_end" and e["reason"] == "done")
    bot.finish()
    every = bot.events()
    assert all(list(e)[0] == "type" for e in every), "an event whose first key is not type"
    assert assistant_texts(bot) == ["echo: hi "]
    assert every[0] == {"type": "hello", "session": str(bot.session), "provider": "echo", "model": ""}
    assert every[-1]["type"] == "exit"
    order = [e["type"] for e in every]
    assert order.index("run_start") < order.index("run_end") < order.index("settled") < order.index("exit")


def test_tools(akern):
    bot = akern()
    bot.type("!sleep 0.3 && echo a; echo b")
    bot.wait_for(lambda e: e["type"] == "run_end")
    bot.finish()
    assert [b["block"]["status"] for b in bot.of("block")] == ["exit 0", "exit 0"]
    ids = [u["id"] for u in bot.of("message")[1]["message"]["content"]]
    [results] = [m for m in bot.of("message") if m["source"] == "results"]
    content = results["message"]["content"]
    assert [r["tool_use_id"] for r in content] == ids, "results not in call order"
    assert [text(r) for r in content] == ["[exit 0]\na\n", "[exit 0]\nb\n"]
    assert [t["stop"] for t in bot.of("turn_end")] == ["tool_use", "end_turn"]
    assert bot.of("run_end")[0]["reason"] == "done"


def test_status(akern):
    bot = akern()
    bot.type("!exit 255;")  # two calls: "exit 255", and an empty one
    bot.wait_for(lambda e: e["type"] == "run_end")
    bot.type("!@nosuch {}")
    bot.wait_for(lambda e: e["type"] == "run_end" and e["run"] == 2)
    bot.finish()
    blocks = {b["call"]: b["block"] for b in bot.of("block")}
    in_order = [blocks[s["call"]] for s in bot.of("tool_start")]
    assert [b["status"] for b in in_order] == ["exit 255", "not run", "not run"]
    assert text(in_order[1]).startswith("[not run]\nno command given")
    assert text(in_order[2]).startswith("[not run]\nno tool named nosuch")


def test_job(akern):
    bot = akern()
    bot.type(call(command="sleep 3; echo job-out", wait=0))  # longer than the run it starts
    bot.process.stdin.close()  # eof at once: the kernel waits for the job
    bot.wait_for(lambda e: e["type"] == "exit", 25)
    assert bot.process.wait(5) == 0
    [job] = bot.of("job")
    id = job["call"]
    note = [m for m in bot.of("message") if m["source"] == "results"][0]["message"]["content"][0]
    assert note["tool_use_id"] == id and text(note).startswith("[a job now")
    assert f"{bot.session}.d/calls/{id}.out" in text(note)
    every = bot.events()
    ended = [n for n, e in enumerate(every) if e["type"] == "message" and e["source"] != "assistant"
             and f"[the job {id} has ended] [exit 0]\njob-out" in text(e["message"]["content"])]
    assert len(ended) == 1 and ended[0] < [e["type"] for e in every].index("exit")
    assert all(r["reason"] == "done" for r in bot.of("run_end"))
    assert (bot.session.parent / f"s.d/calls/{id}.out").read_text() == "job-out\n"


def test_barge(akern):
    """A message never waits for a call: what still runs goes on as a job, at once."""
    bot = akern()
    bot.type("!sleep 3; echo fast")
    bot.wait_for(lambda e: e["type"] == "block" and e["block"]["status"] == "exit 0")  # fast
    t0 = time.monotonic()
    bot.type("next")
    bot.wait_for(lambda e: e["type"] == "message" and e["source"] == "results+inbox", 10)
    assert time.monotonic() - t0 < 1, "the message waited"
    bot.wait_for(lambda e: e["type"] == "message" and "[the job" in json.dumps(e))
    bot.finish()
    slow, fast = [s["call"] for s in bot.of("tool_start")]
    assert [j["call"] for j in bot.of("job")] == [slow]
    [message] = [m for m in bot.of("message") if m["source"] == "results+inbox"]
    a, b, c = message["message"]["content"]
    assert a["tool_use_id"] == slow and text(a).startswith("[a job now")
    assert b["tool_use_id"] == fast and text(b) == "[exit 0]\nfast\n"
    assert c == {"type": "text", "text": "next"}


def test_job_stopped_by_its_note(akern, tmp_path):
    """The command a job's note gives for stopping it does, and all it started."""
    bot = akern()
    pids = tmp_path / "pids"
    bot.type(call(command=f"sleep 37 & echo $! >>{shlex.quote(str(pids))}; wait", wait=0))
    bot.wait_for(lambda e: e["type"] == "run_end")
    until(lambda: pids.exists() and pids.read_text().strip(), 5, "the job did not start")
    note = text([m for m in bot.of("message") if m["source"] == "results"][0]["message"]["content"])
    stop = note.partition("To stop it: ")[2].removesuffix("]")
    bot.type(call(command=stop))
    bot.wait_for(lambda e: e["type"] == "message" and "has ended] [exit 143]" in json.dumps(e))
    until(lambda: gone(int(pids.read_text())), 4, "what the job started still runs")
    bot.finish()
    assert not list((tmp_path / "s.d/calls").glob("*.pid"))


def test_preempt(akern):
    bot = akern()
    bot.type("one two three four five six seven eight")
    bot.wait_for(lambda e: e["type"] == "text_delta")
    bot.type('{"type":"send","content":"stop","when":"now"}')
    bot.wait_for(lambda e: e["type"] == "run_end")
    bot.finish()
    assert [t["stop"] for t in bot.of("turn_end")] == ["aborted", "end_turn"]
    cut, answer = assistant_texts(bot)
    assert cut.startswith("echo: ") and len(cut) < len("echo: one two three four five six seven eight ")
    assert answer == "echo: stop "
    assert bot.of("run_end")[0]["reason"] == "done", "a pre-empted run goes on"


def test_abort(akern):
    bot = akern()
    bot.type("!sleep 30")
    start = bot.wait_for(lambda e: e["type"] == "tool_start")
    time.sleep(0.3)  # the call has started
    bot.type('{"type":"abort"}')
    bot.wait_for(lambda e: e["type"] == "run_end")
    assert [c["call"] for c in bot.of("cancel")] == [start["call"]]
    block = bot.of("block")[0]["block"]
    assert block["status"] == "killed" and text(block).startswith("[killed]")
    assert bot.of("run_end")[0]["reason"] == "aborted"
    bot.type("hi")  # and the kernel carries on
    bot.wait_for(lambda e: e["type"] == "run_end" and e["run"] == 2)
    bot.finish()
    assert bot.of("run_end")[1]["reason"] == "done"


def test_abort_tree(akern, tmp_path):
    bot = akern()
    pids = tmp_path / "pids"
    p = shlex.quote(str(pids))
    # a child; a child that ignores TERM, and its child; and the call's own sleep
    inner = f"trap '' TERM; sleep 32 & echo $! >>{p}; wait"
    bot.type(call(command=f"sleep 31 & echo $! >>{p}; bash -c {shlex.quote(inner)} & echo $! >>{p}; "
                          f"sleep 33 & echo $! >>{p}; wait"))
    until(lambda: pids.exists() and len(pids.read_text().split()) == 4, 15, "the call's processes did not start")
    bot.type('{"type":"abort"}')
    bot.wait_for(lambda e: e["type"] == "run_end")
    assert bot.of("block")[0]["block"]["status"] == "killed"
    assert bot.of("run_end")[0]["reason"] == "aborted"
    until(lambda: all(gone(int(p)) for p in pids.read_text().split()), 5, "left running after abort")
    bot.finish()


def test_abort_jobs(akern, tmp_path):
    bot = akern()
    pids = tmp_path / "pids"
    bot.type(call(command=f"sleep 35 & echo $! >>{shlex.quote(str(pids))}; wait; echo late", wait=0))
    bot.wait_for(lambda e: e["type"] == "run_end")
    [job] = bot.of("job")
    bot.type('{"type":"abort","jobs":true}')
    bot.wait_for(lambda e: e["type"] == "block")
    assert [c["call"] for c in bot.of("cancel")] == [job["call"]]
    assert bot.of("block")[0]["block"]["status"] == "killed"
    until(lambda: all(gone(int(p)) for p in pids.read_text().split()), 4, "the job's sleep still runs")
    bot.finish()
    assert len(bot.of("run_start")) == 1, "a new run started from the killed job's result"
    assert not [m for m in bot.of("message") if "[the job" in text(m["message"]["content"])]


def test_abort_returns_what_waits(akern):
    bot = akern()
    bot.type("one two three four five six seven eight")
    bot.wait_for(lambda e: e["type"] == "text_delta")
    bot.type("later", '{"type":"abort"}')
    bot.wait_for(lambda e: e["type"] == "run_end")
    bot.finish()
    [returned] = bot.of("returned")
    assert returned["content"] == [{"type": "text", "text": "later"}]
    assert [r["reason"] for r in bot.of("run_end")] == ["aborted"]


def test_bad_send(akern):
    bot = akern()
    bot.type('{"type":"send","content":[]}', '{"type":"send"}', '{"type":"send","content":[1,"x",{"no":"type"}]}',
             "{not json", "hi")
    bot.wait_for(lambda e: e["type"] == "run_end")
    bot.finish()
    errors = bot.of("error")
    assert [e["where"] for e in errors].count("send") == 3
    assert [e["where"] for e in errors].count("command") == 1
    assert len(bot.of("run_start")) == 1 and bot.of("run_end")[0]["reason"] == "done"
    assert bot.of("message")[0]["message"]["content"] == [{"type": "text", "text": "hi"}]


def test_resume(akern):
    bot = akern()
    bot.type("hi")
    bot.finish()
    bot = akern()
    bot.type("again")
    bot.finish()
    assert [r["run"] for r in bot.of("run_start")] == [1, 2] == [r["run"] for r in bot.of("run_end")]
    assert len(bot.of("hello")) == 2
    assert [[t["run"], t["turn"]] for t in bot.of("turn_start")] == [[1, 1], [2, 1]]
    request = json.loads((bot.session.parent / "s.d/request.json").read_text())
    assert [text(m["content"]) for m in request["messages"]] == ["hi", "echo: hi ", "again"]
    assert assistant_texts(bot)[-1] == "echo: again "


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGHUP, signal.SIGTERM])
def test_signal(akern, sig):
    """A signal to the kernel's group, as a terminal sends it: everything ends,
    and the session goes on when run again, its unfinished call answered."""
    bot = akern()
    sleep = f"sleep 36.{random.randrange(10**6):06d}"  # its own: other tests run beside it
    bot.type(call(command=sleep, wait=600))
    start = bot.wait_for(lambda e: e["type"] == "tool_start")
    time.sleep(0.3)  # the call has started
    t0 = time.monotonic()
    bot.signal(sig)
    assert bot.process.wait(5) == 128 + sig
    assert time.monotonic() - t0 < 3, "took too long to end"
    until(lambda: group_empty(bot.process.pid), 2, "the kernel's group is not empty")
    assert not any(sleep in line for line in ps()), "the call still runs"

    bot = akern()  # resumed: the unfinished call is answered
    bot.type("hi")
    bot.finish()
    request = json.loads((bot.session.parent / "s.d/request.json").read_text())
    user, assistant, answer = request["messages"]
    assert [m["role"] for m in request["messages"]] == ["user", "assistant", "user"]
    assert [u["id"] for u in assistant["content"] if u["type"] == "tool_use"] == [start["call"]]
    assert [b["type"] for b in answer["content"]] == ["tool_result", "text"]
    assert answer["content"][0]["tool_use_id"] == start["call"]
    assert text(answer["content"][0]).startswith("[interrupted")
    assert [r["run"] for r in bot.of("run_start")] == [1, 2]


def ps() -> list[str]:
    import subprocess
    return subprocess.run(["ps", "-A", "-o", "command="], capture_output=True, text=True).stdout.splitlines()


def test_big(akern):
    bot = akern()
    c = 'head -c 90000 /dev/zero | tr "\\0" x'
    bot.type("!" + "; ".join([c] * 6))
    bot.wait_for(lambda e: e["type"] == "run_end", 45)
    bot.finish()
    blocks = bot.of("block")
    assert len(blocks) == 6
    assert all(text(b["block"]) == "[exit 0]\n" + "x" * 90000 for b in blocks)
    [results] = [m for m in bot.of("message") if m["source"] == "results"]
    assert len(results["message"]["content"]) == 6
    request = json.loads((bot.session.parent / "s.d/request.json").read_text())
    assert len(request["messages"]) == 3  # the last turn's: the question, the calls, their results


def test_long(akern):
    """Long output is not cut here: whether it fits is for the provider to say."""
    bot = akern()
    bot.type("!head -c 5000000 /dev/zero | tr '\\0' x")
    bot.wait_for(lambda e: e["type"] == "run_end")
    bot.finish()
    assert text(bot.of("block")[0]["block"]) == "[exit 0]\n" + "x" * 5_000_000
    assert (bot.dir / "s.stdout").stat().st_size < 2000, "all of it was shown on the screen too"


def test_image(akern, tmp_path):
    """An image a command prints is seen, from a job too; and it is kept as one."""
    (tmp_path / "a.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    bot = akern()
    bot.type("!cat a.png")
    bot.wait_for(lambda e: e["type"] == "run_end")
    bot.type(call(command="sleep 0.5; cat a.png", wait=0))
    late = bot.wait_for(lambda e: e["type"] == "message" and "[the job" in json.dumps(e))
    bot.finish()
    [results, *_] = [m for m in bot.of("message") if m["source"] == "results"]
    image = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}}
    assert results["message"]["content"][0]["content"] == [
        {"type": "text", "text": "[exit 0]\n[image/png, 8 bytes]"}, image]
    assert late["message"]["content"][-1] == image
    assert json.dumps(image) in json.dumps(events(tmp_path / "s.d/context.jsonl"))


def test_subagent(akern, tmp_path):
    bot = akern()
    me = shlex.join([sys.executable, "-m", "akern"])
    bot.type(call(command=f'echo "say hi" | AKERN_PROVIDER=echo {me}', wait=0))
    bot.wait_for(lambda e: e["type"] == "message" and "[the job" in json.dumps(e), 30)
    bot.finish()
    [inner] = [p for p in (tmp_path / "tmp").glob("akern-session-*") if p.is_file()]
    sub = events(inner)
    assert sub[0]["type"] == "hello" and sub[0]["session"] == str(inner) and sub[-1]["type"] == "exit"
    assert [r["reason"] for r in sub if r["type"] == "run_end"] == ["done"]
    [news] = [m for m in bot.of("message") if m["source"] != "assistant" and "[the job" in text(m["message"]["content"])]
    assert "[exit 0]" in text(news["message"]["content"]) and "echo: say hi" in text(news["message"]["content"])


def test_ids(akern, tmp_path):
    """Tool ids come from a model: as file names they are made safe; as data, kept.
    (A command line is any event: here, the assistant message a provider would say.)"""
    bot = akern()
    one, up, slow, unknown = "$(touch pwned1)", "../x", "`touch pwned2`", "$(touch pwned3)"
    uses = [{"type": "tool_use", "id": id, "name": "shell", "input": {"command": command}}
            for id, command in [(one, "echo one"), (up, "echo two"), (slow, "sleep 39")]]
    bot.type(json.dumps({"type": "message", "source": "assistant", "run": 1,
                         "message": {"role": "assistant", "content": uses}}))
    bot.wait_for(lambda e: e["type"] == "tool_start" and e["call"] == slow)
    until(lambda: len(bot.of("block")) == 2, 10, "the quick calls did not end")
    bot.type(json.dumps({"type": "cancel", "call": slow}), json.dumps({"type": "cancel", "call": unknown}))
    bot.wait_for(lambda e: e["type"] == "block" and e["call"] == slow)
    bot.finish()
    assert {b["call"]: b["block"]["status"] for b in bot.of("block")} == {one: "exit 0", up: "exit 0", slow: "killed"}
    assert (tmp_path / "s.d/calls/___x.out").read_text() == "two\n"
    assert not (tmp_path / "s.d/x.out").exists() and not (tmp_path / "x.out").exists()
    assert [p for p in tmp_path.rglob("*.out") if p.parent != tmp_path / "s.d/calls"] == []
    assert not list(tmp_path.rglob("pwned*"))
