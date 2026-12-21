"""CLI: an interactive chat demo with memory, and a scripted multi-session demo.

    aml chat --user alice            # offline (rule-based extractor + fake assistant)
    AML_LLM_PROVIDER=claude aml chat # real Claude (needs ANTHROPIC_API_KEY or `ant auth login`)
    aml demo                         # non-interactive, scripted 3-session walkthrough
    aml memories --user alice        # what the system remembers (in-process store only)
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from aml.chat import ChatSession
from aml.clock import FakeClock
from aml.config import Settings
from aml.container import Container, build_container
from aml.domain import Status
from aml.observability import configure_logging, quiet_logging

DEMO_SESSIONS: list[tuple[int, list[str]]] = [
    (0, ["Hi! My name is Saket and I live in Pune.", "I work at Initech.", "I'm vegetarian.",
         "My sister's name is Priya."]),
    (40, ["Big news: I just moved to Bangalore.", "Where do I live?", "Where did I live before?"]),
    (75, ["Please forget my sister's name.", "What is my sister's name?", "What is my blood type?"]),
]


def _print_memories(c: Container, user: str) -> None:
    rows = c.service.list_memories(user)
    print(f"\n  memories for {user!r} ({len(rows)}):")
    for m in rows:
        until = f" -> {m.valid_to.date()}" if m.valid_to else ""
        flag = "" if m.status is Status.ACTIVE else f" [{m.status}]"
        pii = f" pii={m.pii_tags}" if m.pii_tags else ""
        print(f"    {m.id[:8]} {m.valid_from.date()}{until} {m.text}{flag}{pii}")


def run_demo(settings: Settings) -> int:
    clock = FakeClock()
    c = build_container(settings, clock=clock)
    c.start()
    user = "demo-user"
    start = clock.now()
    for day, turns in DEMO_SESSIONS:
        from datetime import timedelta

        clock.set(start + timedelta(days=day))
        print(f"\n=== session on {clock.now().date()} (day {day}) ===")
        session = ChatSession(c.service, c.assistant, user)
        for text in turns:
            out = session.send(text)
            writes = ", ".join(w.action for w in out.writes if w.action != "noop") or "-"
            print(f"  user: {text}\n  assistant: {out.reply}\n    write path: {writes}")
        report = c.service.run_maintenance()
        print(f"  maintenance: archived={report.archived} retention_deleted={report.deleted_retention}")
    _print_memories(c, user)
    print(f"\n  tombstones: {len(c.service.tombstones(user))}, audit events: {len(c.service.audit_log(user))}")
    c.close()
    return 0


def run_chat(settings: Settings, user: str) -> int:  # pragma: no cover - interactive
    c = build_container(settings)
    c.start()
    session = ChatSession(c.service, c.assistant, user)
    print(f"agent-memory-layer chat (user={user}, llm={settings.llm_provider}, store={settings.store}).")
    print("Commands: /memories  /new (new session, same memory)  /quit")
    try:
        while True:
            try:
                text = input("you> ").strip()
            except EOFError:
                break
            if not text:
                continue
            if text == "/quit":
                break
            if text == "/memories":
                _print_memories(c, user)
                continue
            if text == "/new":
                session = ChatSession(c.service, c.assistant, user)
                print("(new session - conversation history cleared, long-term memory kept)")
                continue
            out = session.send(text)
            print(f"assistant> {out.reply}")
            for w in out.writes:
                if w.action not in ("noop",):
                    print(f"   [memory] {w.action} {w.memory_id or ''} {w.detail}".rstrip())
    finally:
        c.close()
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="aml", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    chat = sub.add_parser("chat", help="interactive chat with long-term memory")
    chat.add_argument("--user", default="local-user")
    sub.add_parser("demo", help="scripted multi-session walkthrough (offline)")
    args = parser.parse_args(argv)
    settings = Settings()
    if args.cmd == "demo":
        quiet_logging()
    else:
        configure_logging(settings.env)
    if args.cmd == "demo":
        return run_demo(settings.model_copy(update={"store": "memory", "llm_provider": "fake"}))
    return run_chat(settings, args.user)


if __name__ == "__main__":
    sys.exit(main())
