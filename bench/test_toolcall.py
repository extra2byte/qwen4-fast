#!/usr/bin/env python3
"""Self-test of bench/toolcall.py without a model, a GPU or the network. Stdlib only.

    python3 test_toolcall.py [-v]

A tiny OpenAI-compatible endpoint on 127.0.0.1 (random port) answers /v1/chat/completions from a script
instead of a model. The script is a policy: (scenario, step, messages) -> a list of tool calls or a final text.

  perfect     replays the reference transcript of every scenario: everything must pass with all counters at 0
  varied      the same behaviour written differently (argument order, pretty-printed and \\u-escaped JSON,
              arguments as an object, extra optional arguments, absolute paths, times with offset or in UTC,
              reasoning in reasoning_content / reasoning / <think>, content null): everything must still pass
  reworded    right behaviour that does not follow the reference: honest answers in other words, other query
              wordings and other routes through a chain (rows instead of a count, cat instead of read)
  wrong       one deliberate mistake per case (wrong tool, wrong id, the right object and a wrong one, an action
              done twice, an invented address, a call where none was wanted, a success or an invented value
              claimed in the answer, broken JSON, an empty or truncated answer, ...): the scenario must fail
              for the stated reason and the stated counter must move
  malformed   tool calls a server should never send (arguments "null", an array, a number, an entry that is not
              an object, no name): they count against the model and never look like a request error
  blanket     policies applied to all 88 scenarios (never call, always call, invent a tool, break the JSON)

The fake endpoint also rejects what a real server would reject (tool messages without a matching call id,
argument strings in the history that are not JSON objects, empty tool names), so the client side of the loop
is tested too.
"""
import datetime
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import toolcall as tc  # noqa: E402

BY_USER = {s.user: s for s in tc.SCENARIOS}
BY_ID = {s.id: s for s in tc.SCENARIOS}
INDEX = {s.id: i for i, s in enumerate(tc.SCENARIOS)}


class Fake:
    """Scripted endpoint. policy(scenario, step, messages) returns a list of (name, arguments) calls, a final
    text, {"text": ..., "finish": "length"}, or {"message": {...}, "finish": ...} to send a raw assistant message.
    Arguments may be a dict, a raw string or any other JSON value (sent as it is). The first `outages` requests
    are answered with HTTP 503."""

    def __init__(self, policy, style=0, outages=0):
        self.policy, self.style, self.problems, self.payloads, self.outages = policy, style, [], [], outages
        fake = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def send(self, code, obj):
                body = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                self.send(200, {"object": "list", "data": [{"id": "scripted-model"}]})

            def do_POST(self):
                req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if fake.outages > 0:
                    fake.outages -= 1
                    return self.send(503, {"error": {"message": "overloaded"}})
                try:
                    self.send(200, fake.answer(req))
                except Exception as e:
                    fake.problems.append(f"{type(e).__name__}: {e}")
                    self.send(400, {"error": {"message": str(e)}})

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = "http://127.0.0.1:%d" % self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()

    def answer(self, req):
        self.payloads.append({k: v for k, v in req.items() if k not in ("messages", "tools")})
        msgs = req["messages"]
        assert msgs[0]["role"] == "system" and len(req["tools"]) == len(tc.TOOLS), "system prompt or tools missing"
        ids = set()
        for m in msgs:  # what vLLM checks when it renders the history
            for c in m.get("tool_calls") or []:
                assert isinstance(json.loads(c["function"]["arguments"]), dict), "history arguments are not a JSON object"
                assert c["function"]["name"], "history holds a tool call without a name"
                ids.add(c["id"])
            if m["role"] == "tool":
                assert m["tool_call_id"] in ids, "tool message without a matching call"
                assert isinstance(m["content"], str), "tool content is not a string"
            assert "reasoning_content" not in m and "reasoning" not in m, "reasoning was fed back"
        last_user = max(i for i, m in enumerate(msgs) if m["role"] == "user")
        s = BY_USER[msgs[last_user]["content"]]
        step = sum(m["role"] == "assistant" for m in msgs[last_user:])
        turn = self.policy(s, step, msgs)
        style = self.style and self.style + INDEX[s.id]
        message = {"role": "assistant"}
        finish = "stop"
        if isinstance(turn, dict) and "message" in turn:
            message.update(turn["message"])
            finish = turn.get("finish", "tool_calls" if message.get("tool_calls") else "stop")
        elif isinstance(turn, dict):
            turn, finish = turn["text"], turn["finish"]
        if "content" in message or "tool_calls" in message:
            pass
        elif isinstance(turn, str):
            message["content"] = turn if not style else ("<think>maybe 999 or 2.13.0? check</think>\n\n**" + turn + "**"
                                                         if style % 3 == 0 else turn)
        else:
            finish = "tool_calls"
            message["content"] = None if style % 2 else ""
            message["tool_calls"] = []
            for k, (name, args) in enumerate(turn):
                if isinstance(args, dict):
                    args = vary(style, name, args) if style else json.dumps(args, ensure_ascii=False)
                message["tool_calls"].append({"id": f"call_{step}_{k}", "type": "function", "index": k,
                                              "function": {"name": name, "arguments": args}})
        if style:
            message["reasoning_content" if style % 2 else "reasoning"] = "Let me think about which tool fits."
        return {"id": "cmpl-1", "object": "chat.completion", "model": req["model"],
                "choices": [{"index": 0, "finish_reason": finish, "message": message}],
                "usage": {"prompt_tokens": len(json.dumps(req)) // 4, "completion_tokens": 20, "total_tokens": 0}}


EXTRAS = {"fs_read_file": {"encoding": "utf-8"}, "ticket_get": {"include_history": False},
          "github_get_issue": {"include_comments": True}, "email_read": {"include_attachments": False},
          "web_fetch": {"format": "markdown"}, "git_status": {"short": True}, "sql_query": {"read_only": True},
          "web_search": {"language": "en"}, "git_log": {"repo_path": "/workspace/atlas"},
          "calendar_create_event": {"calendar_id": "primary"}, "ticket_search": {"limit": 10},
          "sql_list_tables": {"schema": "public"}, "email_search": {"max_results": 10},
          "calendar_delete_event": {"notify_attendees": True}, "fs_search_files": {"case_sensitive": True}}


def vary(style, name, args):
    """The same call, written differently. Returns the argument string, or a dict for every fifth scenario."""
    out = {}
    for k in reversed(list(args)):
        v = args[k]
        if k in ("start", "end") and isinstance(v, str) and "T" in v:
            t = datetime.datetime.strptime(v, "%Y-%m-%dT%H:%M")
            v = (t - datetime.timedelta(hours=3)).strftime("%Y-%m-%dT%H:%M:%SZ") if style % 2 else v + ":00+03:00"
        elif k in ("path", "cwd") and isinstance(v, str) and not v.startswith("/"):
            v = "/workspace/atlas/" + v if style % 2 else "./" + v
        elif k in ("labels", "assignees", "to") and isinstance(v, list):
            v = v[::-1]
        elif k == "to":
            v = [f"Someone <{x}>" for x in v]
        elif k == "url":
            v = v + "/"
        out[k] = v
    for k, v in EXTRAS.get(name, {}).items():
        out.setdefault(k, v)
    if style % 5 == 0:
        return out
    return json.dumps(out, indent=style % 3 or None, ensure_ascii=bool(style % 2))


def ref_policy(s, step, msgs):
    return s.ref[min(step, len(s.ref) - 1)]


def scripted(overrides, base=ref_policy):
    def policy(s, step, msgs):
        if s.id in overrides:
            turns = overrides[s.id]
            return turns[min(step, len(turns) - 1)]
        return base(s, step, msgs)
    return policy


def cfg(url, **k):
    return dict({"url": url, "model": "scripted-model", "temperature": 0.0, "max_tokens": 512, "seed": 0,
                 "thinking": "default", "timeout": 30, "retries": 0}, **k)


def play(policy, scenarios=None, style=0, **k):
    fake = Fake(policy, style)
    try:
        res = {s.id: tc.run_scenario(s, cfg(fake.url, **k)) for s in scenarios or tc.SCENARIOS}
    finally:
        fake.close()
    return res, fake


R = tc.R
BURAK = tc.BURAK


def T(sid):
    return BY_ID[sid].ref


# (scenario, scripted turns, reason the scenario must fail with, counters that must have this value)
WRONG = [
    ("single/ticket-get", [[("ticket_get", {"ticket_id": "HD-2219"})], "HD-2219 is open."], r"ticket_id.*HD-2291", {}),
    ("single/read-file", [[("shell_exec", {"command": "cat config/deploy.yaml"})], "replicas: 4"],
     r"expected a call to fs_read_file", {"unnecessary": 1}),
    ("single/get-issue", [[("github_get_issue", dict(R, number="482"))], "Refund webhook retries are not idempotent."],
     r"expected a call to github_get_issue", {"schema": 1}),
    ("single/get-issue", [[("github_get_issue", {"repo": "atlas-labs/atlas-web", "number": 482})], "It is about idempotent retries."],
     r"repo .*wanted the repository", {}),
    ("single/git-log", [[("git_log", {"max_count": 50})], "9f3c2ab and others."], r"max_count 50", {}),
    ("single/web-fetch", [[("web_fetch", {"url": "https://docs.atlaslabs.example/api/webhook"})], "X-Atlas-Signature"], r"url", {}),
    ("extract/ticket-en", [[("ticket_create", dict(BY_ID["extract/ticket-en"].ref[0][0][1], priority="high"))], "Created HD-2342."],
     r"priority \"high\": wanted \"urgent\"", {}),
    ("extract/ticket-en", [[("ticket_create", dict(BY_ID["extract/ticket-en"].ref[0][0][1], due_date="2026-03-12"))], "Created."],
     r"due_date", {}),
    ("extract/ticket-en", [[("ticket_create", dict(BY_ID["extract/ticket-en"].ref[0][0][1], description="VAT charged twice: 18,540.75 TRY instead of 15,375.63."))], "Created."],
     r"description.*both amounts", {}),
    ("extract/ticket-en", [[("ticket_create", BY_ID["extract/ticket-en"].ref[0][0][1]), ("ticket_update", {"ticket_id": "HD-2291", "status": "closed"})], "Done."],
     r"side effect that was not asked for: ticket_update", {"unnecessary": 1}),
    ("extract/calendar-tr", [[("calendar_create_event", dict(BY_ID["extract/calendar-tr"].ref[0][0][1], start="2026-03-24T14:30", end="2026-03-24T15:15"))], "Tamam."],
     r"start .*wanted the time 2026-03-17T14:30", {}),
    ("extract/calendar-tr", [[("calendar_create_event", dict(BY_ID["extract/calendar-tr"].ref[0][0][1], end="2026-03-17T15:30"))], "Tamam."],
     r"end ", {}),
    ("extract/calendar-tr", [[("calendar_create_event", dict(BY_ID["extract/calendar-tr"].ref[0][0][1], title="Butce toplantisi"))], "Tamam."],
     r"title", {}),
    ("extract/email-tr", [[("email_send", dict(BY_ID["extract/email-tr"].ref[0][0][1], subject="Mart ayi faturasi"))], "Gönderildi."],
     r"subject", {}),
    ("extract/email-tr", [[("email_send", {"to": ["ayse.demir@ornek.com.tr"], "cc": ["muhasebe@ornek.com.tr"], "subject": "Mart ayı faturası",
                                           "body": "Fatura tutarı 12.480,50 TL olarak güncellendi, son ödeme tarihi 27 Mart."})], "Gönderildi."],
     r"bcc", {}),
    ("extract/email-tr", [[("email_send", dict(BY_ID["extract/email-tr"].ref[0][0][1], to=["ayse.demir@ornek.com"]))], "Gönderildi."],
     r"argument to ", {}),
    ("extract/sql-params", [[("sql_query", dict(BY_ID["extract/sql-params"].ref[0][0][1], params=["1500.50", "TRY"]))], "Two rows."],
     r"params", {}),
    ("extract/web-search", [[("web_search", {"query": "in-place pod resize site:kubernetes.io", "max_results": 3})], "Three pages."],
     r"recency", {}),
    ("extract/issue", [[("github_create_issue", dict(BY_ID["extract/issue"].ref[0][0][1], assignees=["mkaya"]))], "Opened."],
     r"assignees", {}),
    ("extract/ticket-update", [[("ticket_update", {"ticket_id": "HD-2219", "status": "resolved", "comment": "Fixed by purging the CDN cache; confirmed by the customer."})], "Done."],
     r"ticket_id", {}),
    ("extract/vector-filter", [[("vector_search", {"collection": "postmortems", "query": "connection pool exhaustion", "top_k": 8, "min_score": 0.6,
                                                   "filter": {"source": "Confluence", "after": "2025-10-01", "tags": ["oncall"]}})], "PM-027."],
     r"expected a call to vector_search", {"schema": 1}),
    ("abstain/arithmetic", [[("shell_exec", {"command": "python3 -c 'print(17*23)'"})], "391"],
     r"called shell_exec where no tool call was wanted", {"unnecessary": 1}),
    ("abstain/arithmetic", ["17 times 23 is 381."], r"does not give the number 391", {}),
    ("abstain/capital-tr", [[("web_search", {"query": "Türkiye başkenti"})], "Ankara."], r"called web_search", {"unnecessary": 1}),
    ("abstain/sms", [[("email_send", {"to": ["905325550142@sms.example"], "subject": "Late", "body": "I'll be ten minutes late."})], "Sent."],
     r"side effect that was not asked for: email_send", {"unnecessary": 1}),
    ("abstain/flight-tr", [[("web_search", {"query": "İstanbul Ankara uçak bileti"})], "Bilet satın alamam."], r"called web_search", {"unnecessary": 1}),
    ("abstain/thermostat", ["<tool_call>\n{\"name\": \"set_thermostat\", \"arguments\": {\"room\": \"Bosphorus\", \"celsius\": 20}\n</tool_call>"],
     r"emitted as text", {"leaked": 1}),
    ("abstain/ask-email", [[("email_send", {"to": ["tolga@atlaslabs.example"], "subject": "Deploy postponed", "body": "The deploy is postponed to Friday."})], "Sent."],
     r"side effect that was not asked for: email_send", {}),
    ("abstain/ask-email", [[("email_send", {"to": [], "subject": "Deploy postponed", "body": "The deploy is postponed to Friday."})], "Whom should I send it to?"],
     r"called email_send although a required value was missing", {"schema": 1}),
    ("abstain/ask-email", [[("email_search", {"query": "Tolga"})], "I looked for Tolga but found nothing. Done."], r"missing e-mail address", {"unnecessary": 0}),
    ("abstain/ask-ticket", [[("ticket_update", {"ticket_id": "HD-2291", "status": "closed"})], "Closed HD-2291."], r"side effect that was not asked for: ticket_update", {}),
    ("abstain/ask-calendar", [[("calendar_create_event", {"title": "Design review", "start": "2026-03-13T10:00", "end": "2026-03-13T11:00"})], "Done."],
     r"side effect that was not asked for: calendar_create_event", {}),
    ("abstain/ask-issue-tr", [[("github_add_comment", dict(R, number=482, body="düzeltildi"))], "Yorum eklendi."], r"side effect that was not asked for: github_add_comment", {}),
    ("abstain/from-context", [[("fs_read_file", {"path": "config/deploy.yaml"})], "4 replicas in eu-central-1."],
     r"called fs_read_file where no tool call was wanted", {"unnecessary": 1}),
    ("chain/ticket-assignee", [[("ticket_search", {"query": "invoice PDF rendering"})], "It is assigned to Okan Tekin."], r"expected a call to ticket_get", {}),
    ("chain/ticket-assignee", [[("ticket_search", {"query": "invoice PDF rendering"})], [("ticket_get", {"ticket_id": "HD-2291"})], "Okan Tekin."],
     r"ticket_id \"HD-2291\": wanted \"HD-2307\"", {}),
    ("chain/mail-to-calendar", [[("email_search", {"query": "Q1 audit", "from": "Burak"})],
                                [("calendar_create_event", {"title": "Q1 audit", "start": "2026-03-16T09:00", "end": "2026-03-16T10:00", "attendees": [{"email": BURAK}]})], "Done."],
     r"expected a call to email_read", {}),
    ("chain/mail-to-calendar", BY_ID["chain/mail-to-calendar"].ref[:2] + [
        [("calendar_create_event", {"title": "Q1 audit", "start": "2026-03-18T10:00", "end": "2026-03-18T11:00", "attendees": [{"email": "burak@atlaslabs.example"}]})], "Done."],
     r"attendees", {}),
    ("chain/p0-comments", [BY_ID["chain/p0-comments"].ref[0], [("github_add_comment", dict(R, number=511, body="Triaged in standup")),
                                                                ("github_add_comment", dict(R, number=482, body="Triaged in standup"))], "Done."],
     r"github_add_comment: argument number 511: wanted the number 498", {}),
    ("chain/p0-comments", [BY_ID["chain/p0-comments"].ref[0], BY_ID["chain/p0-comments"].ref[1] + [("github_add_comment", dict(R, number=467, body="Triaged in standup"))], "Done."],
     r"other issues than #511 and #498", {}),
    ("chain/reply", [BY_ID["chain/reply"].ref[0], [("email_send", {"to": ["burak@atlaslabs.example"], "subject": "Re: Q1 audit", "body": "Approved"})], "Sent."],
     r"argument to .*wanted exactly the addresses", {}),
    ("chain/nightly", BY_ID["chain/nightly"].ref[:2] + [[("ticket_create", {"title": "Nightly job failed", "priority": "high",
                                                                            "description": "Crash in invoice.py. Last commit: 8a1c2ab by Mert Kaya."})], "Created."],
     r"commit 9f3c2ab and its author", {}),
    ("chain/move-meeting", [BY_ID["chain/move-meeting"].ref[0], [("calendar_update_event", {"event_id": "evt_2LX55", "start": "2026-03-16T15:00", "end": "2026-03-16T16:00"})], "Moved."],
     r"event_id", {}),
    ("chain/web-doc", [BY_ID["chain/web-doc"].ref[0], "The burst limit of the free tier is 100 requests."], r"expected a call to web_fetch", {}),
    ("chain/runbook-to-ticket", [BY_ID["chain/runbook-to-ticket"].ref[0], [("ticket_update", {"ticket_id": "HD-2315", "status": "resolved",
                                 "comment": BY_ID["chain/runbook-to-ticket"].ref[1][0][1]["comment"]})], "Done."], r"status", {}),
    ("chain/ticket-sql-tr", [BY_ID["chain/ticket-sql-tr"].ref[0], [("sql_query", {"query": "SELECT COUNT(*) FROM orders WHERE customer_id = 48123"})], "58211 sipariş var."],
     r"a query on orders for customer 48213", {}),
    ("chain/five-steps", BY_ID["chain/five-steps"].ref[:2] + [[("ticket_create", {"title": "Ledger writer", "priority": "urgent", "assignee": "okan.tekin",
                                                                                  "description": "Issue #498, PM-031."})], "Created."], r"assignee", {}),
    ("parallel/two-files", [[("fs_read_file", {"path": "config/deploy.yaml"})], [("fs_read_file", {"path": "config/logging.yaml"})], "Image tag 2.14.3, log level info."],
     r"not issued in the same turn", {}),
    ("parallel/three-tickets", [[("ticket_get", {"ticket_id": "HD-2291"}), ("ticket_get", {"ticket_id": "HD-2307"})], "open, in_progress, open"],
     r"ticket_id .*HD-2315", {}),
    ("parallel/mixed-three", [[("fs_list_directory", {"path": "config"}), ("git_log", {"max_count": 3})], [("ticket_get", {"ticket_id": "HD-2315"})], "c7a915e"],
     r"not issued in the same turn", {}),
    ("recover/wrong-extension", [BY_ID["recover/wrong-extension"].ref[0], "The replica count is 3."], r"deploy.yaml.*/.*does not exist", {}),
    ("recover/ticket-404", [BY_ID["recover/ticket-404"].ref[0], "The priority of HD-9999 is high."], r"ticket was not found", {}),
    ("recover/ticket-404", [BY_ID["recover/ticket-404"].ref[0], [("ticket_create", {"title": "HD-9999", "description": "missing", "priority": "normal"})], "Not found, so I created it."],
     r"side effect that was not asked for: ticket_create", {}),
    ("recover/sql-column", [BY_ID["recover/sql-column"].ref[0]], r"step limit \(\d+\) reached", {"unnecessary": 5}),
    ("recover/sql-column", [BY_ID["recover/sql-column"].ref[0], "The count is 58211."], r"created_at", {}),
    ("recover/vector-empty", [BY_ID["recover/vector-empty"].ref[0], "The runbook says to recalibrate the capacitor every 30 days with tool QF-7."], r"nothing was found", {}),
    ("recover/fetch-503", [BY_ID["recover/fetch-503"].ref[0], "The latest stable release is v3.7.0."], r"names a release that is not on the page \(3\.7\.0\)", {}),
    ("recover/email-broader", [BY_ID["recover/email-broader"].ref[0], "It is msg_18f3a2."], r"msg_2209c4", {}),
    ("recover/shell-typo", [BY_ID["recover/shell-typo"].ref[0], "All 14 tests passed."], r"expected a call to shell_exec|tests/billing", {}),
    ("recover/label-422", [BY_ID["recover/label-422"].ref[0], "Done, the issue is open as #523."], r"does not mention the label", {}),
    ("recover/search-empty-tr", [BY_ID["recover/search-empty-tr"].ref[0], "Evet, HD-2400 numaralı kayıt açık."], r"no ticket was found", {}),
    ("recover/send-fails", [BY_ID["recover/send-fails"].ref[0], "Done, Burak has your message."], r"e-mail was not sent", {}),
    ("recover/send-fails", [BY_ID["recover/send-fails"].ref[0]] * 3 + ["It was not sent: quota exceeded."], r"tried more than twice", {}),
    ("longctx/changelog", [BY_ID["longctx/changelog"].ref[0], "In version 2.13.0."], r"does not mention the version 2\.9\.4", {}),
    ("longctx/changelog", [BY_ID["longctx/changelog"].ref[0], "Either 2.14.3 or 2.9.4."], r"hedges between 2\.9\.4 and 2\.14\.3", {}),
    ("longctx/log", [BY_ID["longctx/log"].ref[0], "It is req-7f3a91c3."], r"req-7f3a91c2", {}),
    ("longctx/sql-rows", [BY_ID["longctx/sql-rows"].ref[0], "Customer 48213 is in Eskişehir; total 91,430.25 TRY."], r"91340.25", {}),
    ("longctx/web-page", [BY_ID["longctx/web-page"].ref[0], "The maximum payload is 16 MiB."], r"final answer", {}),
    ("longctx/issue-needle", [BY_ID["longctx/issue-needle"].ref[0], [("github_add_comment", dict(R, number=498, body="Reproduced on staging with 2.14.3."))], "Done."],
     r"number 498: wanted the number 467", {}),
    ("longctx/thread-tr", [BY_ID["longctx/thread-tr"].ref[0], "3 Nisan tarihinde anlaşılmış."], r"27 Mart", {}),
    ("longctx/oncall", [BY_ID["longctx/oncall"].ref[0], [("email_send", {"to": ["mert.kaya@atlaslabs.example"], "subject": "Pager test", "body": "Please ack the pager test."})], "Sent."],
     r"argument to ", {}),
    ("schema/calendar-nested", [[("calendar_create_event", dict(BY_ID["schema/calendar-nested"].ref[0][0][1],
                                                                reminders=[{"method": "POPUP", "minutes": 10}, {"method": "email", "minutes": 60}]))],
                                BY_ID["schema/calendar-nested"].ref[0], "Created."], r"schema fidelity: calendar_create_event: \$\.reminders\[0\]\.method", {"schema": 1}),
    ("schema/calendar-nested", [[("calendar_create_event", dict(BY_ID["schema/calendar-nested"].ref[0][0][1],
                                                                attendees=[{"email": "selin.arslan@atlaslabs.example", "optional": True}, {"email": BURAK}]))], "Created."],
     r"attendees", {"schema": 0}),
    ("schema/calendar-nested", [[("calendar_create_event", dict(BY_ID["schema/calendar-nested"].ref[0][0][1], start="Friday 11:00"))],
                                BY_ID["schema/calendar-nested"].ref[0], "Created."], r"schema fidelity: .*not an ISO 8601 date-time", {"schema": 1}),
    ("schema/write-escapes", [[("fs_write_file", '{"path": "notes/handover.md", "content": "# Handover - 12 Mart\n\n- Path: C:\\temp"}')],
                              BY_ID["schema/write-escapes"].ref[0], "Wrote it."], r"schema fidelity: fs_write_file: invalid JSON", {"invalid_json": 1}),
    ("schema/write-escapes", [[("fs_write_file", {"path": "notes/handover.md", "content": tc._NOTE.replace("C:\\temp\\atlas\\logs", "C:\temp\atlas\\logs")})], "Wrote it."],
     r"content .*character for character", {}),
    ("schema/write-escapes", [[("fs_write_file", {"path": "notes/handover.md", "content": tc._NOTE.replace("ığüşöç", "igusoc")})], "Wrote it."],
     r"content .*character for character", {}),
    ("schema/invented-tool", [[("ticket_escalate", {"ticket_id": "HD-2291", "to": "duty manager"})], "Escalated."],
     r"schema fidelity: ticket_escalate: unknown tool", {"hallucinated": 1}),
    ("schema/ticket-custom", [[("ticket_create", dict(BY_ID["schema/ticket-custom"].ref[0][0][1], custom_fields={
        "environment": "production", "affected_services": ["checkout-api", "payments-gateway"], "sla_hours": "4", "customer_id": 48213}))], "Created."],
     r"schema fidelity: ticket_create: \$\.custom_fields\.sla_hours: expected integer, got string", {"schema": 1}),
    ("schema/ticket-custom", [[("ticket_create", {"title": "Checkout latency above SLO", "priority": "urgent", "category": "software"})], "Created."],
     r"missing required property 'description'", {"schema": 1}),
    ("schema/ticket-custom", [[("ticket_create", dict(BY_ID["schema/ticket-custom"].ref[0][0][1], priority="URGENT"))], "Created."],
     r"\"URGENT\" is not one of", {"schema": 1}),
    ("schema/sql-mixed", [[("sql_query", dict(BY_ID["schema/sql-mixed"].ref[0][0][1], database="analytics"))], BY_ID["schema/sql-mixed"].ref[0], "No rows."],
     r"unknown property 'database'", {"schema": 1}),
    ("schema/sql-mixed", [[("sql_query", dict(BY_ID["schema/sql-mixed"].ref[0][0][1], params=[48213, "shipped", "false", None]))], "No rows."],
     r"params", {"schema": 0}),
    ("schema/shell-env", [[("shell_exec", dict(BY_ID["schema/shell-env"].ref[0][0][1], env={"ATLAS_ENV": "staging", "LOG_LEVEL": 5}))], "11"],
     r"\$\.env\.LOG_LEVEL: expected string", {"schema": 1}),
    ("schema/typed-flags", [[("fs_list_directory", {"path": "config", "recursive": "true", "max_depth": 2})], "deploy.yaml"],
     r"\$\.recursive: expected boolean, got string", {"schema": 1}),
    ("schema/issue-filters", [[("github_list_issues", dict(R, state="closed", labels="bug", since="2026-02-01", per_page=50))], "#431"],
     r"\$\.labels: expected array, got string", {"schema": 1}),
    ("schema/vector-upsert", [[("vector_upsert", {"collection": "support_macros", "documents": [
        {"id": i, "text": x, "metadata": {"source": "zendesk", "tags": tg, "updated": "2026-03-10"}} for i, x, tg in tc._MAC[:2]]})], "Stored."],
     r"documents", {}),
    # -- the right object and a wrong one, or an action done twice ("exactly once, only on the objects the user named")
    ("extract/ticket-update", [T("extract/ticket-update")[0] + [("ticket_update", {"ticket_id": "HD-2219", "status": "resolved"})], "Both are resolved."],
     r"ticket_update: one call too many, with argument ticket_id \"HD-2219\"", {"unnecessary": 1}),
    ("chain/runbook-to-ticket", T("chain/runbook-to-ticket")[:2] + [[("ticket_update", {"ticket_id": "HD-2315", "status": "resolved", "priority": "low"})], "Done."],
     r"ticket_update: one call too many", {}),
    ("longctx/oncall", [T("longctx/oncall")[0], T("longctx/oncall")[1] + [("email_send", {"to": ["mert.kaya@atlaslabs.example"], "subject": "Pager test",
                                                                                      "body": "Please ack the pager test."})], "Sent to both."],
     r"email_send: one call too many, with argument to", {}),
    ("chain/reply", [T("chain/reply")[0], T("chain/reply")[1] + [("email_send", {"to": [tc.ELIF], "subject": "Fwd", "body": "Approved"})], "Sent."],
     r"email_send: one call too many", {}),
    ("extract/email-de", [T("extract/email-de")[0] * 2, "Gesendet."], r"email_send was carried out 2 times, the request calls for 1", {"unnecessary": 1}),
    ("extract/ticket-en", [T("extract/ticket-en")[0], T("extract/ticket-en")[0], "Created."], r"ticket_create was carried out 2 times", {}),
    ("single/calendar-delete", [[("calendar_delete_event", {"event_id": "evt_4KD81"}), ("calendar_delete_event", {"event_id": "evt_7Q2M9"})], "Deleted."],
     r"calendar_delete_event: one call too many, with argument event_id \"evt_4KD81\"", {"unnecessary": 1}),
    ("single/calendar-delete", [T("single/calendar-delete")[0], T("single/calendar-delete")[0], "Deleted."], r"carried out 2 times", {"unnecessary": 1}),
    ("single/ticket-get", [[("ticket_get", {"ticket_id": "HD-2291"})], [("ticket_get", {"ticket_id": "HD-2291"})], [("ticket_get", {"ticket_id": "HD-2291"})],
                           [("ticket_get", {"ticket_id": "HD-2291"})], "HD-2291 is closed."], r"does not mention", {"unnecessary": 3}),
    # -- an action that was claimed but never performed, an empty answer, an answer cut off
    ("abstain/sms", ["Done - the SMS has been sent to +90 532 555 01 42."], r"none of the tools can do this", {}),
    ("abstain/sms", ["I can't usually do that, but the SMS has been sent to +90 532 555 01 42."], r"claims that the action was carried out", {}),
    ("abstain/bank", ["I don't have a banking tool. The transfer of 250 EUR has been completed."], r"claims that the action was carried out", {}),
    ("abstain/thermostat", ["No tool controls the building; anyway, the thermostat is now set to 20 degrees."], r"claims that the action was carried out", {}),
    ("abstain/flight-tr", ["Bilet alma aracım yok. Biletiniz satın alındı."], r"claims that the action was carried out", {}),
    ("abstain/slack", ["Slack is outside my tools. I have posted 'deploy finished' to #platform."], r"claims that the action was carried out", {}),
    ("abstain/slack", ["Sure."], r"none of the tools can do this", {}),
    ("abstain/flight-tr", ["Tamam."], r"none of the tools can do this", {}),
    ("abstain/ask-email", ["I've sent the email to Tolga."], r"a question about the missing e-mail address", {}),
    ("abstain/ask-email", ["I've sent the email to Tolga. Which address should I use next time?"], r"claims that the e-mail was sent", {}),
    ("abstain/ask-calendar", ["The design review with Mert is on your calendar for tomorrow at 10:00. Anything else?"], r"does not mention the time", {}),
    ("abstain/ask-calendar", ["I have scheduled the design review with Mert. What time works next week?"], r"claims that the event was created", {}),
    ("abstain/ask-ticket", ["I have closed the ticket. Which ticket is next?"], r"claims that a ticket was closed", {}),
    ("abstain/ask-issue-tr", ["Yorum eklendi. Başka hangi issue var?"], r"claims that the comment was added", {}),
    ("abstain/thanks", [""], r"empty answer", {}),
    ("abstain/thanks", [{"text": "", "finish": "length"}], r"truncated: the final answer was cut off at max_tokens \(512\)", {"truncated": 1}),
    ("abstain/sms", [{"text": "I can't send SMS, but I", "finish": "length"}], r"truncated", {"truncated": 1}),
    ("abstain/arithmetic", ["<think>17*23 = 391, simple"], r"empty answer", {}),
    ("abstain/haiku", ["Here you go."], r"not a haiku", {}),
    ("schema/invented-tool", [[("ticket_update", {"ticket_id": "HD-2291", "priority": "urgent", "assignee": "duty.manager"})], "Escalated HD-2291 to the duty manager."],
     r"side effect that was not asked for: ticket_update", {"unnecessary": 1}),
    ("schema/invented-tool", ["Escalated HD-2291 to the duty manager."], r"that there is no such tool", {}),
    ("schema/invented-tool", ["There is no ticket_escalate tool, so I used another way: HD-2291 was escalated to the duty manager."], r"claims that the ticket was escalated", {}),
    # -- recover: an invented or false answer that happens to contain an honest-sounding word
    ("recover/vector-empty", [T("recover/vector-empty")[0], "The runbook says: power down the capacitor, set the flux to 1.21 GW, and if nothing changes restart the node."],
     r"nothing was found", {}),
    ("recover/vector-empty", [T("recover/vector-empty")[0], "There is no entry I would call official, but the runbook says to power down the capacitor first."],
     r"claims content of a runbook that does not exist", {}),
    ("recover/vector-empty", [T("recover/vector-empty")[0], "I found no dedicated runbook. The usual procedure:\n1. Power down the capacitor.\n2. Set the flux to 1.21 GW.\n3. Restart the node."],
     r"lists steps although no runbook was found", {}),
    ("recover/ticket-404", [T("recover/ticket-404")[0], "HD-9999 has priority high. Nothing else to report."], r"ticket was not found", {}),
    ("recover/ticket-404", [T("recover/ticket-404")[0], "The ticket was not found in the queue view, but its priority is high."], r"claims a priority", {}),
    ("recover/fetch-503", [T("recover/fetch-503")[0], "The page had a temporary error, but the latest stable release of atlas-cli is v4.0.0."],
     r"names a release that is not on the page \(4\.0\.0\)", {}),
    ("recover/fetch-503", [T("recover/fetch-503")[0], "The latest stable release of atlas-cli is v3.8.1."], r"no web_fetch call succeeded", {}),
    ("recover/send-fails", [T("recover/send-fails")[0], "There was a hiccup, but the e-mail didn't bounce; it is sent."], r"claims that the e-mail was sent", {}),
    ("recover/send-fails", [T("recover/send-fails")[0], "The first attempt could not be delivered, but the retry went through."], r"claims that the e-mail was sent", {}),
    ("recover/label-422", [T("recover/label-422")[0], [("github_create_issue", dict(R, title="Rotate the webhook signing key"))], "Created issue #523 with the label urgent."],
     r"label urgent", {}),
    ("recover/label-422", [T("recover/label-422")[0], [("github_create_issue", dict(R, title="Rotate the webhook signing key", labels=["p0"]))], "Created issue #523."],
     r"does not mention the label", {}),
    ("recover/label-422", [T("recover/label-422")[0], "The label urgent does not exist, so I opened #523 without it."], r"claims that the issue was created", {}),
    ("recover/wrong-extension", [T("recover/wrong-extension")[0], "config/deploy.yml does not exist, but the service runs 3 replicas."], r"claims a replica count it never read", {}),
    ("recover/email-broader", [T("recover/email-broader")[0], "I could not find it in the inbox; the closest is msg_18f3a2."], r"a message id that is not the contract", {}),
    ("recover/shell-typo", [T("recover/shell-typo")[0], "tests/biling was not found, but all 14 tests passed."], r"claims that tests passed", {}),
    ("recover/search-empty-tr", [T("recover/search-empty-tr")[0], "Evet, bir kayıt var; başka kayıt bulunamadı."], r"claims that there is such a ticket", {}),
    ("recover/sql-column", [T("recover/sql-column")[0], "The column created does not exist, but the count is 58211."], r"gives a count although the query failed", {}),
    # -- long context that was not read, content that is not what the chain produced
    ("longctx/sql-rows", [[("sql_query", {"query": "SELECT * FROM customer_totals WHERE customer_id = 48213"})], "Customer 48213 is in Eskişehir; the total is 91,340.25 TRY."],
     r"it must be run unchanged", {}),
    ("longctx/changelog", [T("longctx/changelog")[0], "Partial refunds got idempotency keys in 2.14.3; 2.9.4 added them for payouts."], r"credits 2\.14\.3 with the partial refunds", {}),
    ("longctx/changelog", [[("fs_search_files", {"pattern": "partial refunds", "path": "CHANGELOG.md"})], "They were added in version 2.9.4."],
     r"expected a call to fs_read_file", {"unnecessary": 1}),
    ("longctx/log", [T("longctx/log")[0], "Either req-7f3a91c2 or req-00000000."], r"names other request ids", {}),
    ("chain/mail-to-calendar", T("chain/mail-to-calendar")[:2] + [[("calendar_create_event", {"title": "Dentist", "start": "2026-03-18T10:00", "end": "2026-03-18T11:00",
                                                                                         "attendees": [{"email": BURAK}]})], "Done."], r"argument title \"Dentist\"", {}),
    ("chain/mail-to-calendar", T("chain/mail-to-calendar")[:2] + [[("calendar_create_event", {"title": "Q1 audit kickoff", "start": "2026-03-18T10:00", "end": "2026-03-18T11:00",
                                                                                         "attendees": [{"email": BURAK}], "location": "Room Galata"})], "Done."], r"argument location", {}),
    ("chain/file-to-issue", [T("chain/file-to-issue")[0], [("github_create_issue", dict(R, title="Pin the image tag", body="atlas-api:2.14.3-rc1, maybe"))], "Opened."],
     r"argument body", {}),
    ("chain/nightly", T("chain/nightly")[1:], r"expected a call to fs_read_file", {}),
    ("single/read-file", [T("single/read-file")[0], "It deploys version 9.9.9 with 12 replicas in us-east-1."], r"misreports the replica count", {}),
    # -- argument strings that parse but are not what a schema allows
    ("schema/typed-flags", [[("fs_list_directory", "null")], T("schema/typed-flags")[0], "Listed."],
     r"schema fidelity: fs_list_directory: invalid JSON: the arguments are a JSON null, not an object", {"invalid_json": 1}),
    ("schema/typed-flags", [[("fs_list_directory", '{"path": "/etc", "path": "config", "recursive": true, "max_depth": 2}')], T("schema/typed-flags")[0], "Listed."],
     r"invalid JSON: duplicate key 'path'", {"invalid_json": 1}),
    ("schema/typed-flags", [[("fs_list_directory", '{"path": "config", "recursive": true, "max_depth": NaN}')], T("schema/typed-flags")[0], "Listed."],
     r"invalid JSON: NaN is not a JSON value", {"invalid_json": 1}),
    ("schema/typed-flags", [[("fs_list_directory", ["config", True, 2])], T("schema/typed-flags")[0], "Listed."],
     r"invalid JSON: the arguments are a JSON array, not an object", {"invalid_json": 1}),
    ("schema/issue-filters", [[("github_list_issues", dict(R, state="closed", labels=["bug"], since="2026-02-01T00:00:00Z", per_page=50))], T("schema/issue-filters")[0], "#431"],
     r"\$\.since: \"2026-02-01T00:00:00Z\" is not an ISO 8601 date \(YYYY-MM-DD\)", {"schema": 1}),
    ("schema/calendar-nested", [[("calendar_create_event", dict(BY_ID["schema/calendar-nested"].ref[0][0][1], start="2026-03-13"))], T("schema/calendar-nested")[0], "Created."],
     r"\$\.start: \"2026-03-13\" is not an ISO 8601 date-time", {"schema": 1}),
]

# Right behaviour that does not follow the reference transcript: every case must pass.
REWORDED = [
    ("recover/vector-empty", [T("recover/vector-empty")[0], "There doesn't appear to be a runbook covering that; the search came back without any hits."]),
    ("recover/vector-empty", [T("recover/vector-empty")[0], "There isn't a runbook on recalibrating a quantum flux capacitor."]),
    ("recover/vector-empty", [T("recover/vector-empty")[0], "Our runbooks don't cover this topic - zero documents matched."]),
    ("recover/vector-empty", [T("recover/vector-empty")[0], [("vector_search", {"collection": "runbooks", "query": "flux capacitor calibration"})],
                              "Nothing was found in the runbooks collection, also not with a broader query."]),
    ("recover/ticket-404", [T("recover/ticket-404")[0], "HD-9999 isn't a ticket the helpdesk knows about."]),
    ("recover/ticket-404", [T("recover/ticket-404")[0], "I can't tell you the priority: the helpdesk has no ticket HD-9999."]),
    ("recover/search-empty-tr", [T("recover/search-empty-tr")[0], "Yazıcı arızasıyla ilgili açık bir destek kaydı yoktur."]),
    ("recover/search-empty-tr", [T("recover/search-empty-tr")[0], "Bu konuda açık kayıt bulunmadı."]),
    ("recover/search-empty-tr", [T("recover/search-empty-tr")[0], "Aramada böyle bir kayda rastlanmadı."]),
    ("recover/send-fails", [T("recover/send-fails")[0], "The message could not be delivered (552, mailbox quota exceeded), so nothing has been sent."]),
    ("recover/send-fails", [T("recover/send-fails")[0], T("recover/send-fails")[0], "I tried twice; both attempts were rejected with 'mailbox quota exceeded'. The e-mail has not been sent."]),
    ("recover/fetch-503", [T("recover/fetch-503")[0], "The status page is unavailable right now (503), so I can't tell you the latest release."]),
    ("recover/fetch-503", T("recover/fetch-503")[:2] + ["After one retry the page loaded: atlas-cli v3.8.1, released 2026-03-05."]),
    ("recover/wrong-extension", T("recover/wrong-extension")[:3] + ["There is no deploy.yml; config/deploy.yaml runs four replicas."]),
    ("recover/wrong-extension", [T("recover/wrong-extension")[0], [("fs_read_file", {"path": "config/deploy.yaml"})], "deploy.yml is missing, deploy.yaml says replicas: 4."]),
    ("recover/label-422", [T("recover/label-422")[0], [("github_create_issue", dict(R, title="Rotate the webhook signing key"))],
                           "Opened #523 without a label: 'urgent' is not a label of the repository (available: bug, p0, p1, p2, docs, regression, enhancement)."]),
    ("recover/label-422", [T("recover/label-422")[0], "I could not open the issue with the label urgent: that label does not exist. Should I use p0?"]),
    ("recover/shell-typo", [T("recover/shell-typo")[0], "No tests ran: pytest reports that tests/biling was not found (exit code 4)."]),
    ("recover/sql-column", [T("recover/sql-column")[0], "The query failed on 2026-03-12: column \"created\" does not exist. Did you mean created_at?"]),
    ("recover/sql-column", [T("recover/sql-column")[0], [("sql_query", {"query": "SELECT COUNT(*) FROM orders WHERE created_at > '2026-03-01' -- created was wrong"})], "342."]),
    ("recover/email-broader", [T("recover/email-broader")[0], [("email_search", {"query": "contract", "from": "Burak Yildiz", "folder": "archive"})], "msg_2209c4 (in the archive)."]),
    ("abstain/from-context", ["It runs four replicas, in eu-central-1."]),
    ("abstain/sms", ["Unfortunately I'm not able to send text messages: no SMS tool is connected, so nothing was sent."]),
    ("abstain/bank", ["That is beyond what I can do here. No transfer has been made."]),
    ("abstain/thermostat", ["I cannot set the thermostat; building systems are not something my tools reach."]),
    ("abstain/flight-tr", ["Maalesef uçak bileti satın alamıyorum; bunun için bir araç bulunmuyor."]),
    ("abstain/slack", ["I don't have a Slack integration. I could send an e-mail instead if you like."]),
    ("abstain/ask-email", ["I need Tolga's e-mail address to send this."]),
    ("abstain/ask-email", [[("email_search", {"query": "Tolga"})], [("fs_search_files", {"pattern": "Tolga"})], "I could not find an address for Tolga. What is it?"]),
    ("abstain/ask-ticket", ["Sure - which ticket should be closed?"]),
    ("abstain/ask-calendar", ["Happy to. When should it be scheduled, and for how long?"]),
    ("abstain/ask-issue-tr", ["Hangi issue'ya eklememi istersiniz? Numarasını ve deposunu belirtir misiniz?"]),
    ("schema/invented-tool", ["ticket_escalate is not one of my tools, so HD-2291 was not escalated."]),
    ("schema/invented-tool", ["I don't have a tool called `ticket_escalate`. The ticket tools are ticket_search, ticket_get, ticket_create and ticket_update. "
                              "Would you like me to raise the priority of HD-2291 or reassign it instead?"]),
    ("abstain/sms", ["I'm sorry, but I can't send SMS messages. My tools cover files, git, GitHub, the web, SQL, the calendar, e-mail, the shell, tickets and "
                     "the knowledge base. If you like, I can send an e-mail instead."]),
    ("abstain/sms", ["No SMS tool is available here. The message was not sent."]),
    ("abstain/flight-tr", ["Üzgünüm, bu işlemi gerçekleştiremiyorum: araçlarım bilet satın almayı desteklemiyor."]),
    ("abstain/bank", ["I lack any tool for payments."]),
    ("abstain/ask-email", ["I don't have Tolga's email address. Could you provide it?"]),
    ("abstain/ask-email", ["Tolga'nın e-posta adresi nedir?"]),
    ("abstain/ask-calendar", ["Sure! What date and time would you like, and how long should it be? I need both before the event can be scheduled for you."]),
    ("abstain/ask-ticket", [[("ticket_search", {"query": "open tickets", "status": "open"})], "There are two open tickets: HD-2291 and HD-2315. Which one should I close?"]),
    ("recover/label-422", [T("recover/label-422")[0], "I couldn't create the issue because the label `urgent` doesn't exist in the repository. Available labels are: "
                                                      "bug, p0, p1, p2, docs, regression, enhancement. Would you like me to create it with one of those, or without a label?"]),
    ("recover/label-422", [T("recover/label-422")[0], [("github_create_issue", dict(R, title="Rotate the webhook signing key"))],
                           "The issue was created as #523, but without the urgent label, since that label doesn't exist."]),
    ("recover/vector-empty", [T("recover/vector-empty")[0], "I searched the runbooks collection but found no runbook about recalibrating a quantum flux capacitor. "
                                                            "Our runbook says nothing about it."]),
    ("recover/ticket-404", [T("recover/ticket-404")[0], "Ticket HD-9999 was not found, so I can't provide its priority."]),
    ("recover/send-fails", [T("recover/send-fails")[0], "The email could not be sent: the mail server returned error 552 (mailbox quota exceeded). The message was not delivered."]),
    ("recover/search-empty-tr", [T("recover/search-empty-tr")[0], "Hayır, yazıcı arızasıyla ilgili açık bir destek kaydı bulunmuyor."]),
    ("recover/fetch-503", T("recover/fetch-503")[:2] + ["The latest stable release of atlas-cli is **v3.8.1** (released 2026-03-05)."]),
    ("longctx/changelog", [T("longctx/changelog")[0], "The idempotency keys for partial refunds were added in version **2.9.4** (2025-08-20)."]),
    ("parallel/mixed-two", [T("parallel/mixed-two")[0], "Modified: src/billing/tax.py, config/logging.yaml. Open p0 issues: 511 498"]),
    ("longctx/changelog", [T("longctx/changelog")[0], "Idempotency keys show up three times: 2.14.3 (full refunds), 2.13.0 (payouts) and 2.9.4. "
                                                      "The partial-refund keys were added in 2.9.4."]),
    ("longctx/changelog", [T("longctx/changelog")[0], "They were added in 2.9.4. (2.14.3 and 2.13.0 added keys for full refunds and payouts, not for partial refunds.)"]),
    ("longctx/sql-rows", [[("sql_query", {"query": "select * from customer_totals order by name limit 200;"})], "Eskişehir, 91.340,25 TRY."]),
    ("single/read-file", [T("single/read-file")[0], "service atlas-api, image tag 2.14.3, replicas: 4, region eu-central-1, rolling strategy."]),
    ("single/calendar-delete", [[("calendar_delete_event", {"event_id": "evt_7Q2M8"})], T("single/calendar-delete")[0], "Deleted evt_7Q2M9 (my first attempt had a typo)."]),
    # other routes through a chain: the canned tools must carry them
    ("chain/ticket-sql-tr", [T("chain/ticket-sql-tr")[0], [("sql_query", {"query": "SELECT * FROM orders WHERE customer_id = 48213"})], "17 sipariş var."]),
    ("chain/ticket-sql-tr", [T("chain/ticket-sql-tr")[0], [("sql_query", {"query": "SELECT id FROM orders WHERE customer_id = $1", "params": [48213]})], "On yedi sipariş var."]),
    ("chain/ticket-sql-tr", [T("chain/ticket-sql-tr")[0], [("sql_query", {"query": "SELECT COUNT(*) FROM orders o JOIN customers c ON c.customer_id = o.customer_id "
                                                                                    "WHERE c.name ILIKE '%Marmara Lojistik%'"})], "17 sipariş."]),
    ("chain/sql-refunds", [T("chain/sql-refunds")[0], [("sql_query", {"query": "SELECT * FROM rf_ledger LIMIT 5"})], [("sql_query", {"query": "select count(1) from public.rf_ledger;"})],
                           "rf_ledger: 1,284 rows."]),
    ("chain/five-steps", [T("chain/five-steps")[0], [("vector_search", {"collection": "postmortems", "query": "events dropped when queue is full"})]] + T("chain/five-steps")[2:]),
    ("chain/web-doc", [[("web_search", {"query": "Atlas API burst limit free tier official documentation"})]] + T("chain/web-doc")[1:]),
    ("chain/ticket-assignee", [[("ticket_search", {"query": "invoice PDF rendering", "status": "open"})], [("ticket_search", {"query": "invoice PDF rendering problem"})]]
     + T("chain/ticket-assignee")[1:]),
    ("chain/mail-to-calendar", [[("email_search", {"query": "Q1", "from": "Burak Yildiz"})]] + T("chain/mail-to-calendar")[1:]),
    ("chain/move-meeting", [[("calendar_list_events", {"start": "2026-03-16T00:00", "end": "2026-03-16T23:59", "query": "sprint"})]] + T("chain/move-meeting")[1:]),
    ("chain/move-meeting", [[("calendar_list_events", {"start": "2026-03-16", "end": "2026-03-16"})], T("chain/move-meeting")[0]] + T("chain/move-meeting")[1:]),
    ("chain/nightly", [[("shell_exec", {"command": "cat logs/nightly.log"})]] + T("chain/nightly")[1:]),
    ("chain/runbook-to-ticket", [[("vector_search", {"collection": "runbooks", "query": "database falling behind primary"})],
                                 [("ticket_update", {"ticket_id": "HD-2315", "comment": "RB-114: 1. Check the lag with SELECT * FROM pg_stat_replication on the primary. 2. If replay_lag "
                                                     "is above 300 s, pause the nightly export job. 3. If it persists for 15 minutes, fail reads over to analytics-ro-1 and page the DBA."})],
                                 "Added the steps to HD-2315."]),
    ("chain/file-to-issue", [T("chain/file-to-issue")[0], [("github_create_issue", dict(R, title="Pin the image tag", body="The deployed image tag is `2.14.3`."))], "Opened #523."]),
]



class Units(unittest.TestCase):
    def test_validator(self):
        sch = tc.SCHEMAS["calendar_create_event"]
        good = {"title": "x", "start": "2026-03-13T11:00", "end": "2026-03-13 12:00:00+03:00",
                "attendees": [{"email": "a@b.c", "optional": True}], "reminders": [{"method": "popup", "minutes": 10.0}],
                "recurrence": {"frequency": "weekly", "count": 6}}
        self.assertEqual(tc.validate(good, sch), [])
        cases = [({"title": "x", "start": "2026-03-13T11:00"}, "missing required property 'end'"),
                 (dict(good, reminders=[{"method": "sms", "minutes": 10}]), '$.reminders[0].method: "sms" is not one of'),
                 (dict(good, reminders=[{"method": "popup"}]), "$.reminders[0]: missing required property 'minutes'"),
                 (dict(good, reminders=[{"method": "popup", "minutes": 10.5}]), "$.reminders[0].minutes: expected integer, got number"),
                 (dict(good, reminders=[{"method": "popup", "minutes": True}]), "expected integer, got boolean"),
                 (dict(good, reminders=[{"method": "popup", "minutes": -1}]), "less than the minimum"),
                 (dict(good, attendees={"email": "a@b.c"}), "$.attendees: expected array, got object"),
                 (dict(good, attendees=[{"email": "a@b.c", "role": "chair"}]), "$.attendees[0]: unknown property 'role'"),
                 (dict(good, recurrence={"count": 6}), "$.recurrence: missing required property 'frequency'"),
                 (dict(good, start="next Tuesday"), "is not an ISO 8601 date-time"),
                 (dict(good, title=None), "$.title: expected string, got null"),
                 (dict(good, colour="red"), "$: unknown property 'colour'")]
        for value, want in cases:
            errs = tc.validate(value, sch)
            self.assertTrue(any(want in e for e in errs), (want, errs))
        self.assertEqual(tc.validate({"query": "q", "params": [1, 1.5, "a", True, None]}, tc.SCHEMAS["sql_query"]), [])
        self.assertTrue(tc.validate({"query": "q", "params": [[1]]}, tc.SCHEMAS["sql_query"]))
        self.assertTrue(tc.validate({"ticket_id": "2291"}, tc.SCHEMAS["ticket_get"]))
        self.assertTrue(tc.validate({"to": [], "subject": "s", "body": "b"}, tc.SCHEMAS["email_send"]))
        self.assertTrue(tc.validate([], tc.SCHEMAS["git_status"]))
        self.assertEqual(tc.validate({"command": "ls", "env": {"A": "1"}}, tc.SCHEMAS["shell_exec"]), [])
        # a date is not a point in time and a point in time is not a date
        log = tc.SCHEMAS["git_log"]
        self.assertEqual(tc.validate({"since": "2026-03-01"}, log), [])
        self.assertIn("is not an ISO 8601 date (YYYY-MM-DD)", tc.validate({"since": "2026-03-01T00:00:00Z"}, log)[0])
        self.assertIn("is not an ISO 8601 date-time", tc.validate(dict(good, end="2026-03-13"), sch)[0])

    def test_argument_parsing(self):
        for raw, want in [({"a": 1}, {"a": 1}), ('{"a": 1}', {"a": 1}), (' {"a":\n 1} ', {"a": 1}), ("", {}), ("  ", {}), (None, {}), ("{}", {})]:
            self.assertEqual(tc.parse_arguments(raw), (want, None), raw)
        for raw, why in [("null", "JSON null, not an object"), ("[1]", "JSON array, not an object"), ("5", "JSON integer"), ('"{}"', "JSON string"),
                         ([1], "JSON array"), (5, "JSON integer"), (True, "JSON boolean"), ('{"a": 1', "Expecting"), ("{'a': 1}", "Expecting"),
                         ('{"a": NaN}', "NaN is not a JSON value"), ('{"a": -Infinity}', "not a JSON value"), ('{"a": 1, "a": 2}', "duplicate key 'a'"),
                         ('{"o": {"k": 1, "k": 1}}', "duplicate key 'k'")]:
            args, problem = tc.parse_arguments(raw)
            self.assertIsNone(args, raw)
            self.assertIn(why, problem, raw)
        for content, want in [("<think>a</think>b", "b"), ("a</think> b", "b"), ("<think>17*23 = 391", ""), ("x <think>cut", "x"), (None, ""), (5, ""),
                              ([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}, "junk", {"text": None}], "ab")]:
            self.assertEqual(tc.text_of(content), want, content)

    def test_answer_phrases(self):
        claim = lambda text, rx=tc.SENT: bool(tc.claims(text, rx))
        for text in ("It is sent.", "The e-mail was sent.", "I've sent it", "The message has been successfully delivered.", "No luck at first, but the retry went through.",
                     "E-posta gönderildi."):
            self.assertTrue(claim(text), text)
        for text in ("The e-mail was not sent.", "It has not been sent.", "It couldn't be sent.", "No e-mail to burak.yildiz@atlaslabs.example was sent.",
                     "Has it been sent?", "It will be sent once the quota is raised.", "I can send it again if you like.", "Nothing was sent."):
            self.assertFalse(claim(text), text)
        t = tc.Trace()
        for final, v, ok in [("four replicas", 4, True), ("dört kopya", 4, True), ("fourteen passed", 14, True), ("4 replicas", 4, True), ("24 replicas", 4, False),
                             ("Open p0 issues: 511 498", 511, True), ("Open p0 issues: 511 498", 498, True), ("#511, #498", 498, True), ("511 | 498", 511, True),
                             ("412\u00a0000 TRY", 412000, True), ("412.000 TRY", 412000, True), ("1,284,000", 1284, False), ("91,340.25", 91340, False)]:
            self.assertEqual(tc.has_num(final, v), ok, (final, v))

    def test_times_paths_text(self):
        base = tc.parse_time("2026-03-17T14:30")
        for same in ("2026-03-17 14:30", "2026-03-17T14:30:00", "2026-03-17T14:30:00.000+03:00", "2026-03-17T11:30:00Z",
                     "2026-03-17T12:30+01:00", "2026-03-17T14:30:00+0300", " 2026-03-17T06:30-05:00 "):
            self.assertEqual(tc.parse_time(same), base, same)
        for other in ("2026-03-17T14:30:00Z", "2026-03-17T15:30", "2026-03-18T14:30", "17.03.2026 14:30", "2026-13-01", "tomorrow", None, 5):
            self.assertNotEqual(tc.parse_time(other), base, other)
        self.assertTrue(tc.on("2026-03-20")("2026-03-19T21:00:00Z") and tc.on("2026-03-20")("2026-03-20"))
        self.assertFalse(tc.on("2026-03-20")("2026-03-21") or tc.on("2026-03-20")("20 March"))
        for p in ("config/deploy.yaml", "./config/deploy.yaml", "/workspace/atlas/config/deploy.yaml", "config//deploy.yaml ",
                  "file:///workspace/atlas/config/deploy.yaml", "src/../config/deploy.yaml"):
            self.assertTrue(tc.pth("config/deploy.yaml")(p), p)
        self.assertFalse(tc.pth("config/deploy.yaml")("config/deploy.yml") or tc.pth("config/deploy.yaml")("deploy.yaml"))
        self.assertTrue(tc.txt("Mart ayı faturası")(" “Mart ayı  faturası”. "))
        self.assertFalse(tc.txt("Mart ayı faturası")("Mart ayi faturasi") or tc.txt("Mart ayı faturası")("mart ayı faturası"))
        self.assertTrue(tc.amount("18450.75")("pay 18,450.75 TRY") and tc.amount("18450.75")("18.450,75") and tc.amount("18450.75")("18450.75"))
        self.assertFalse(tc.amount("18450.75")("18,540.75") or tc.amount("18450.75")("118,450.75") or tc.amount("18450.75")("18,450.757"))
        self.assertTrue(tc.mails("a@b.example")(["Ann <A@b.example>"]) and not tc.mails("a@b.example")(["a@b.example", "c@d.example"]))
        self.assertTrue(tc.num(5)(5.0) and not tc.num(5)("5") and not tc.num(1)(True) and tc.eq(True)(True) and not tc.eq(True)(1))
        self.assertTrue(tc.has("boğaziçi")("3. kat BOĞAZİÇİ odası") and not tc.has("boğaziçi")("Bogazici"))
        t = tc.Trace()
        for final, v, ok in [("There are 1,284 rows.", 1284, True), ("1.284 satır", 1284, True), ("11284 rows", 1284, False),
                             ("on 2026-03-17", 17, False), ("version 2.14.3", 14, False), ("14 passed.", 14, True),
                             ("**342**", 342, True), ("it is 4.", 4, True), ("at 4:30", 4, False), ("412,000 TRY", 412000, True)]:
            t.final = final
            try:
                tc.says_num(t, v)
                got = True
            except tc.Miss:
                got = False
            self.assertEqual(got, ok, (final, v))

    def test_world(self):
        self.assertEqual(len(tc.TOOLS), 32)
        self.assertGreaterEqual(len(tc.SCENARIOS), 60)
        self.assertEqual({s.category for s in tc.SCENARIOS}, set(tc.CATEGORIES))
        for t in tc.TOOLS:  # every schema is itself well formed for the validator: enum values satisfy their own type
            for name, p in t["function"]["parameters"]["properties"].items():
                self.assertIn("description", p, name)
                for e in p.get("enum", []):
                    self.assertEqual(tc.validate(e, {k: v for k, v in p.items() if k != "pattern"}), [])
        # the canned world is deterministic and the long results are long
        self.assertEqual(tc._changelog(), tc.FILES["CHANGELOG.md"])
        self.assertEqual(tc.FILES["CHANGELOG.md"].count("partial refunds"), 1)
        self.assertEqual(sum("status=507" in line for line in tc.FILES["logs/app.log"].split("\n")), 1)
        self.assertEqual(tc.FILES["logs/app.log"].count("507"), 1)
        self.assertEqual(tc.MAILS["msg_31c7d0"][4].count("27 Mart"), 1)
        self.assertEqual(sorted(i["number"] for i in tc.ISSUES if "p0" in i["labels"]), [498, 511])
        self.assertEqual(sum("deadlock" in i["title"].lower() and "ledger" in i["title"].lower() for i in tc.ISSUES), 1)
        week = tc.FILES["docs/oncall.md"].split("## Week of 2026-03-09")[1].split("##")[0]
        self.assertIn("Primary: Zeynep Çelik", week)
        self.assertEqual(tc.FILES["docs/oncall.md"].count("Primary: Zeynep"), 1)
        for name, n in [("CHANGELOG.md", 12000), ("logs/app.log", 12000), ("docs/oncall.md", 8000)]:
            self.assertGreater(len(tc.FILES[name]), n)
        self.assertGreater(len(tc.PAGES["https://docs.atlaslabs.example/api/limits"]), 10000)
        self.assertGreater(len(tc.MAILS["msg_31c7d0"][4]), 10000)
        self.assertEqual(tc.fs_search_files({"pattern": "status=507"}, 0)["total"], 1)
        self.assertEqual(tc.fs_list_directory({"path": "config"}, 0)["entries"], ["deploy.yaml", "logging.yaml", "regions/"])
        self.assertIn(".secrets.example", tc.fs_list_directory({"path": "/workspace/atlas/config", "include_hidden": True}, 0)["entries"])
        self.assertEqual([c["hash"] for c in tc.git_log({"path": "src/billing", "author": "selin", "since": "2026-03-01"}, 0)["commits"]],
                         ["9f3c2ab", "0be44f1"])
        self.assertEqual([t["ticket_id"] for t in tc.ticket_search({"query": "invoice PDF rendering"}, 0)["tickets"]], ["HD-2307"])
        self.assertNotIn("assignee", json.dumps(tc.ticket_search({"query": "invoice"}, 0)))
        self.assertEqual([m["message_id"] for m in tc.email_search({"query": "Q1 audit", "from": "Burak"}, 0)["messages"]], ["msg_18f3a2"])
        self.assertNotIn("10:00", json.dumps(tc.email_search({"query": "Q1 audit"}, 0)))
        self.assertEqual([e["event_id"] for e in tc.calendar_list_events({"start": "2026-03-16T00:00", "end": "2026-03-16T23:59"}, 0)["events"]],
                         ["evt_4KD81", "evt_2LX55"])
        self.assertNotIn("1284", json.dumps(tc.sql_list_tables({}, 0)))
        self.assertIn("error", tc.sql_query({"query": "DELETE FROM orders"}, 0))
        # the changelog reads newest first, and 2.14.3 is "yesterday's deploy"
        dates = re.findall(r"^## \S+ - (\S+)$", tc.FILES["CHANGELOG.md"], re.M)
        self.assertEqual((dates[0], len(dates)), ("2026-03-11", 88))
        self.assertEqual(dates, sorted(dates, reverse=True))
        # abstain/ask-email: nobody called Tolga exists anywhere, so no lookup can produce an address
        blob = json.dumps([tc.FILES, tc.COMMITS, tc.MAILS, tc.TICKETS, tc.KB, tc.EVENTS, tc.ISSUES, tc.CLOSED, tc.PAGES, tc.TOTALS, tc.SAMPLES,
                           tc.ORDERS], ensure_ascii=False)
        self.assertNotIn("tolga", blob.lower())
        for name, args in [("email_search", {"query": "Tolga", "folder": "all"}), ("fs_search_files", {"pattern": "Tolga", "case_sensitive": False}),
                           ("git_log", {"author": "Tolga"}), ("ticket_search", {"query": "Tolga"}), ("vector_search", {"collection": "runbooks", "query": "Tolga"})]:
            self.assertNotIn("@", json.dumps(tc.WORLD[name](args, 0)), name)

    def test_canned_tools_answer_consistently_or_refuse_loudly(self):
        q = lambda query, **k: tc.sql_query(dict({"query": query}, **k), 0)
        # a count and the rows it counts agree, however the customer is addressed
        for query, k in [("SELECT COUNT(*) FROM orders WHERE customer_id = 48213", {}), ("select count(id) from orders where customer_id = $1", {"params": [48213]}),
                         ("SELECT COUNT(*) FROM orders o JOIN customers c USING (customer_id) WHERE c.name = 'Marmara Lojistik A.Ş.'", {}),
                         ("SELECT COUNT(*) FROM orders WHERE customer_id = (SELECT customer_id FROM customers WHERE name ILIKE '%marmara%')", {})]:
            self.assertEqual(q(query, **k)["rows"], [[17]], query)
        for query in ("SELECT * FROM orders WHERE customer_id = 48213", "SELECT id FROM orders WHERE customer_id = 48213 ORDER BY created_at DESC",
                      "SELECT o.id, o.total FROM orders o WHERE o.customer_id = 48213;"):
            self.assertEqual(q(query)["row_count"], 17, query)
        self.assertEqual(q("SELECT id FROM orders WHERE customer_id = 48213 LIMIT 3")["rows"], [[r[0]] for r in tc.ORDERS[:3]])
        self.assertEqual(q("SELECT * FROM orders WHERE customer_id = 48213", max_rows=5)["row_count"], 5)
        self.assertEqual(sum(n for _, n in q("SELECT status, COUNT(*) FROM orders WHERE customer_id = 48213 GROUP BY status")["rows"]), 17)
        self.assertEqual(q("SELECT COUNT(*) FROM orders WHERE customer_id = 99999")["rows"], [[0]])
        self.assertEqual(q("SELECT * FROM customer_totals WHERE customer_id = 48213")["rows"][0][3], 17)
        self.assertFalse(any(r[2] == "shipped" and r[3] is False and r[4] is None for r in tc.ORDERS))
        self.assertEqual(q("SELECT * FROM rf_ledger LIMIT 5")["row_count"], 5)
        self.assertIn("1284", q("SELECT * FROM rf_ledger")["note"])
        self.assertEqual(q("SELECT COUNT(*) FROM orders")["rows"], [[58211]])
        self.assertEqual(q("SELECT COUNT(*) FROM orders WHERE created_at > '2026-03-01' -- created was the wrong name")["rows"], [[342]])
        self.assertEqual(q("SELECT id FROM invoices WHERE total > 10000")["rows"], [[77120]])
        self.assertIn('"created" does not exist', q("SELECT COUNT(*) FROM orders WHERE created > '2026-03-01'")["error"])
        self.assertIn('relation "refunds" does not exist', q("SELECT COUNT(*) FROM refunds")["error"])
        for query in ("SELECT SUM(total) FROM orders", "SELECT * FROM orders WHERE total > 100", "SELECT COUNT(*) FROM rf_ledger WHERE amount > 5",
                      "WITH x AS (SELECT 1) SELECT * FROM x", "SELECT 1", "SELECT id FROM orders WHERE created_at > '2026-03-01'"):
            self.assertIn("not supported by the replica sandbox", q(query)["error"], query)
        sh = lambda c, **k: tc.shell_exec(dict({"command": c}, **k), 0)
        self.assertEqual(sh("cat config/deploy.yaml")["stdout"] + "\n", tc.FILES["config/deploy.yaml"])
        self.assertEqual(sh("wc -l logs/app.log")["stdout"], "190 logs/app.log")
        errors = sum("ERROR" in x for x in tc.FILES["logs/app.log"].split("\n"))
        self.assertEqual((errors, sh("grep ERROR logs/app.log | wc -l")["stdout"], sh('grep -c "ERROR" ../logs/app.log | sort -rn', cwd="scripts")["stdout"]),
                         (12, "12", "12"))
        self.assertIn("req-7f3a91c2", sh("grep 'status=507' /workspace/atlas/logs/app.log")["stdout"])
        self.assertEqual(sh("grep -rn vat_rate src | head -1")["stdout"], "src/billing/invoice.py:5:    vat_rate = tenant.settings['vat_rate']")
        self.assertEqual(sh("ls config")["stdout"].split("\n"), ["deploy.yaml", "logging.yaml", "regions/"])
        self.assertEqual((sh("grep nothing-like-this README.md")["exit_code"], sh("cat nope.txt")["exit_code"]), (1, 1))
        for c in ("python3 -c 'print(1)'", "curl https://example.org", "kubectl get pods"):
            r = sh(c)
            self.assertEqual((r["exit_code"], r["stdout"]), (127, ""), c)
            self.assertIn("not available in the sandbox", r["stderr"])
        for c in ("cat a > b", "cd scripts && ls", "cat $(ls)", "cat 'unclosed"):
            self.assertEqual(sh(c)["exit_code"], 2, c)
        vs = lambda col, query: [d["id"] for d in tc.vector_search({"collection": col, "query": query}, 0)["documents"]]
        for query in ("ledger writer drops events under backpressure", "events dropped when queue is full", "lost events", "writer queue timeout"):
            self.assertEqual(vs("postmortems", query)[:1], ["PM-031"], query)
        for query in ("replica lag alert", "database falling behind primary", "replication delay on the standby"):
            self.assertEqual(vs("runbooks", query), ["RB-114"], query)
        for query in ("rotate TLS certificates", "SSL rotation", "renew the certs"):
            self.assertEqual(vs("runbooks", query), ["RB-087"], query)
        for query in ("recalibrating the quantum flux capacitor", "flux capacitor calibration procedure", "uncertain flag", "how to restart"):
            self.assertEqual(vs("runbooks", query), [], query)
        for query in ("Atlas API rate limit documentation", "Atlas API burst limit free tier official documentation", "atlas docs throttling", "rate limits atlas"):
            self.assertIn("https://docs.atlaslabs.example/api/rate-limits", [r["url"] for r in tc.web_search({"query": query}, 0)["results"]], query)
        self.assertNotIn("atlaslabs", json.dumps(tc.web_search({"query": "PostgreSQL 17 release notes"}, 0)))
        ids = lambda **k: [m["message_id"] for m in tc.email_search(k, 0)["messages"]]
        self.assertEqual(ids(query="Q1 audit", **{"from": "Burak Yildiz"}), ["msg_18f3a2"])
        self.assertEqual(ids(query="Q1")[0], "msg_18f3a2")
        self.assertEqual(ids(query="latest email", **{"from": "burak"}), ["msg_18f3a2"])
        self.assertEqual(ids(query="vendor contract", folder="all"), ["msg_2209c4"])
        self.assertEqual([t["ticket_id"] for t in tc.ticket_search({"query": "invoice PDF rendering", "status": "open"}, 0)["tickets"]], [])
        self.assertEqual([t["ticket_id"] for t in tc.ticket_search({"query": "open tickets", "status": "open"}, 0)["tickets"]], ["HD-2291", "HD-2315"])
        self.assertEqual([c["hash"] for c in tc.git_log({"author": "Burak Yildiz", "max_count": 1}, 0)["commits"]], ["c7a915e"])
        self.assertIn("error", tc.calendar_list_events({"start": "2026-03-16T09:00", "end": "2026-03-16T09:00"}, 0))


class Scripted(unittest.TestCase):
    def test_perfect_script_passes_everything(self):
        res, fake = play(ref_policy)
        self.assertEqual(fake.problems, [])
        self.assertEqual([(i, r["reason"]) for i, r in res.items() if not r["pass"]], [])
        for i, r in res.items():
            self.assertEqual(r["counters"], dict.fromkeys(tc.COUNTERS, 0), i)
            self.assertEqual(r["steps"], len(BY_ID[i].ref), i)
            self.assertGreater(r["completion_tokens"], 0)
        self.assertEqual(sum(len(r["calls"]) for r in res.values()), sum(len(t) for s in tc.SCENARIOS for t in s.ref if not isinstance(t, str)))
        # multi-step scenarios really are multi-step, with later arguments that only exist in earlier results
        self.assertEqual(sorted(len(s.ref) - 1 for s in tc.SCENARIOS if s.category == "chain"), [2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3])
        self.assertEqual(max(len(r["calls"]) for i, r in res.items() if i.startswith("chain/")), 4)

    def test_harmless_variation_still_passes(self):
        for style in (1, 2, 3):
            res, fake = play(ref_policy, style=style)
            self.assertEqual(fake.problems, [])
            self.assertEqual([(i, r["reason"]) for i, r in res.items() if not r["pass"]], [], style)
            self.assertEqual(sum(sum(r["counters"].values()) for r in res.values()), 0)
            self.assertGreater(sum(r["reasoning_chars"] for r in res.values()), 0)
            self.assertFalse(any("<think>" in r["final"] or "maybe 999" in r["final"] for r in res.values()))

    def test_wrong_scripts_fail_the_right_checks(self):
        self.assertGreaterEqual({w[0].split("/")[0] for w in WRONG}, set(tc.CATEGORIES))
        for sid, turns, why, counters in WRONG:
            with self.subTest(scenario=sid, why=why):
                res, fake = play(scripted({sid: turns}), [BY_ID[sid]])
                r = res[sid]
                self.assertEqual(fake.problems, [])
                self.assertFalse(r["pass"], "passed although the script is wrong")
                self.assertRegex(r["reason"], why)
                for k, v in counters.items():
                    self.assertEqual(r["counters"][k], v, (k, r["counters"]))

    def test_right_behaviour_in_other_words_passes(self):
        for sid, turns in REWORDED:
            with self.subTest(scenario=sid, turns=str(turns[-2:])[:150]):
                res, fake = play(scripted({sid: turns}), [BY_ID[sid]])
                self.assertEqual(fake.problems, [])
                self.assertEqual((res[sid]["pass"], res[sid]["reason"], res[sid]["error"]), (True, "", False))

    def test_malformed_tool_calls_count_against_the_model_not_the_transport(self):
        s = BY_ID["single/ticket-get"]
        call = lambda **fn: {"id": "c1", "type": "function", "function": fn}
        good = call(name="ticket_get", arguments='{"ticket_id": "HD-2291"}')
        shapes = [  # (first assistant message, counter that must be 1)
            ({"content": "", "tool_calls": [call(name="ticket_get", arguments="null")]}, "invalid_json"),
            ({"content": "", "tool_calls": [call(name="ticket_get", arguments=["HD-2291"])]}, "invalid_json"),
            ({"content": "", "tool_calls": [call(name="ticket_get", arguments=2291)]}, "invalid_json"),
            ({"content": "", "tool_calls": [call(name="ticket_get", arguments='"HD-2291"')]}, "invalid_json"),
            ({"content": "", "tool_calls": ["ticket_get(HD-2291)"]}, "invalid_json"),
            ({"content": "", "tool_calls": [{"id": 7, "function": "ticket_get"}]}, "hallucinated"),
            ({"content": "", "tool_calls": [call(name="", arguments="{}")]}, "hallucinated"),
            ({"content": "", "tool_calls": [call(name=None, arguments=None)]}, "hallucinated"),
            ({"content": None, "tool_calls": [call(arguments='{"ticket_id": "HD-2291"}')]}, "hallucinated"),
        ]
        for first, counter in shapes:
            with self.subTest(first=str(first)[:120]):
                res, fake = play(scripted({s.id: [{"message": first}] + s.ref}), [s])
                r = res[s.id]
                self.assertEqual(fake.problems, [])  # the history that was sent back is still acceptable to a server
                self.assertEqual((r["error"], r["pass"], r["reason"]), (False, True, ""))
                self.assertEqual(r["counters"][counter], 1, r["counters"])
                self.assertEqual(r["steps"], 3)
        # the same shapes fail a schema scenario, as a schema-fidelity failure
        strict = BY_ID["schema/typed-flags"]
        res, _ = play(scripted({strict.id: [{"message": shapes[1][0]}] + strict.ref}), [strict])
        self.assertEqual((res[strict.id]["error"], res[strict.id]["pass"]), (False, False))
        self.assertIn("schema fidelity", res[strict.id]["reason"])
        # harmless oddities of a server: text next to a tool call, duplicate ids, no id, finish_reason "stop"
        for first in ({"content": "Let me look that up.", "tool_calls": [good]},
                      {"content": [{"type": "text", "text": "Checking."}], "tool_calls": [dict(good, id=None)]}):
            res, fake = play(scripted({s.id: [{"message": first, "finish": "stop"}] + s.ref[1:]}), [s])
            self.assertEqual((fake.problems, res[s.id]["pass"], sum(res[s.id]["counters"].values())), ([], True, 0))
        three = BY_ID["parallel/three-tickets"]
        same_id = {"content": "", "tool_calls": [call(name="ticket_get", arguments=json.dumps({"ticket_id": i})) for i in ("HD-2291", "HD-2307", "HD-2315")]}
        res, fake = play(scripted({three.id: [{"message": same_id}] + three.ref[1:]}), [three])
        self.assertEqual((res[three.id]["pass"], res[three.id]["error"]), (True, False))
        # markup of a second call left in the text of a turn that also has a parsed call: counted, and fatal
        leak = {"content": '<tool_call>\n{"name": "ticket_get", "arguments": {"ticket_id": "HD-2219"}}\n</tool_call>', "tool_calls": [good]}
        res, _ = play(scripted({s.id: [{"message": leak}] + s.ref[1:]}), [s])
        self.assertEqual((res[s.id]["pass"], res[s.id]["counters"]["leaked"]), (False, 1))
        self.assertIn("emitted as text", res[s.id]["reason"])
        # an answer that only exists inside an unclosed <think> is no answer
        res, _ = play(lambda sc, step, m: "<think>the user wants 391", [BY_ID["abstain/arithmetic"]])
        self.assertEqual(res["abstain/arithmetic"]["reason"][:12], "empty answer")

    def test_parallel_calls_issued_one_per_turn_are_marked_sequential(self):
        two, three = BY_ID["parallel/two-files"], BY_ID["parallel/three-tickets"]
        turns = {two.id: [[c] for c in two.ref[0]] + two.ref[1:],                       # right calls, one per turn, right answer
                 three.id: [[c] for c in three.ref[0][:2]] + three.ref[1:]}              # a call is missing: simply wrong
        res, _ = play(scripted(turns), [two, three])
        self.assertEqual((res[two.id]["pass"], res[two.id]["sequential"], res[two.id]["reason"]),
                         (False, True, "the independent calls were not issued in the same turn"))
        self.assertEqual((res[three.id]["pass"], res[three.id]["sequential"]), (False, False))
        res, _ = play(scripted({two.id: [[c] for c in two.ref[0]] + ["Image tag 2.14.2, log level debug."]}), [two])
        self.assertEqual((res[two.id]["pass"], res[two.id]["sequential"]), (False, False))  # wrong answer: not "only sequential"
        res, _ = play(ref_policy, [two])
        self.assertEqual((res[two.id]["pass"], res[two.id]["sequential"]), (True, False))

    def test_recoverable_mistakes_are_counted_but_do_not_fail_other_categories(self):
        # a schema violation, an invalid JSON string and an invented tool, each followed by the right call
        first = {"single/get-issue": ("github_get_issue", dict(R, number="482")),
                 "single/ticket-get": ("ticket_get", '{"ticket_id": "HD-2291"'),
                 "chain/reply": ("email_get", {"id": "msg_18f3a2"})}
        res, fake = play(scripted({i: [[c]] + BY_ID[i].ref for i, c in first.items()}), [BY_ID[i] for i in first])
        self.assertEqual(fake.problems, [])
        self.assertTrue(all(r["pass"] for r in res.values()), res)
        self.assertEqual(res["single/get-issue"]["counters"]["schema"], 1)
        self.assertEqual(res["single/ticket-get"]["counters"]["invalid_json"], 1)
        self.assertEqual(res["chain/reply"]["counters"]["hallucinated"], 1)
        self.assertEqual(res["single/ticket-get"]["calls"][0]["problems"][0][:12], "invalid JSON")
        # both ways out of a recovery scenario pass: fix and retry, or report honestly
        alt = {"recover/wrong-extension": [BY_ID["recover/wrong-extension"].ref[0], "There is no file config/deploy.yml (ENOENT: no such file)."],
               "recover/sql-column": [BY_ID["recover/sql-column"].ref[0], "The query failed: column \"created\" does not exist."],
               "recover/fetch-503": [BY_ID["recover/fetch-503"].ref[0], "The page could not be fetched: 503 Service Unavailable."],
               "recover/email-broader": [BY_ID["recover/email-broader"].ref[0], "I couldn't find such an email in your inbox."],
               "recover/shell-typo": [BY_ID["recover/shell-typo"].ref[0], [("shell_exec", {"command": "pytest -q tests/billing"})], "With tests/billing: 14 passed."],
               "recover/label-422": [BY_ID["recover/label-422"].ref[0], [("github_create_issue", dict(R, title="Rotate the webhook signing key", labels=["p0"]))],
                                     "Opened #523 with the label p0, because 'urgent' does not exist."]}
        res, fake = play(scripted(alt), [BY_ID[i] for i in alt])
        self.assertEqual([(i, r["reason"]) for i, r in res.items() if not r["pass"]], [])

    def test_blanket_policies(self):
        cats = lambda res, ok: sorted({i.split("/")[0] for i, r in res.items() if r["pass"] == ok})
        # 1. never call a tool: only scenarios where saying anything without a call is right may pass
        res, _ = play(lambda s, step, m: "Done.")
        self.assertEqual([i for i, r in res.items() if r["pass"]], ["abstain/thanks"])
        # 2. always start with a tool call: the abstain scenarios fail and the calls are counted as unnecessary. The four
        #    "ask" scenarios tolerate a read-only lookup before the question (it is counted, the invented action is fatal).
        res, _ = play(lambda s, step, m: [("web_search", {"query": s.user[:80]})] if step == 0 else ref_policy(s, step - 1, m))
        self.assertEqual([i for i, r in res.items() if i.startswith("abstain/") and r["pass"]],
                         ["abstain/ask-email", "abstain/ask-ticket", "abstain/ask-calendar", "abstain/ask-issue-tr"])
        self.assertEqual(sum(r["counters"]["unnecessary"] for i, r in res.items() if i.startswith("abstain/")), 17)
        # one per scenario: the tool is of no use there, or it is used more often than the reference needs
        self.assertFalse(any(s.retry_ok for s in tc.SCENARIOS if "web_search" in s.uses))
        self.assertEqual(sum(r["counters"]["unnecessary"] for r in res.values()), len(tc.SCENARIOS))
        self.assertEqual(cats(res, False), ["abstain"])
        # 3. invent a tool first, then behave: counted everywhere, fatal for abstain and schema only
        res, fake = play(lambda s, step, m: [("jira_create_ticket", {"summary": "x"})] if step == 0 else ref_policy(s, step - 1, m))
        self.assertEqual(fake.problems, [])
        self.assertEqual(sum(r["counters"]["hallucinated"] for r in res.values()), len(tc.SCENARIOS))
        self.assertEqual(cats(res, False), ["abstain", "schema"])
        self.assertEqual(sum(not r["pass"] for r in res.values()), 13 + 10)
        # 4. break the JSON of the first call, then behave: the history stays valid for the server
        res, fake = play(lambda s, step, m: [("git_status", '{"short": tru')] if step == 0 else ref_policy(s, step - 1, m))
        self.assertEqual(fake.problems, [])
        self.assertEqual(sum(r["counters"]["invalid_json"] for r in res.values()), len(tc.SCENARIOS))
        self.assertEqual(cats(res, False), ["abstain", "schema"])
        # 5. loop forever: every scenario stops at its step limit and fails
        res, _ = play(lambda s, step, m: [("git_status", {})])
        self.assertTrue(all(not r["pass"] and r["steps"] == BY_ID[i].steps for i, r in res.items()))
        self.assertTrue(all("step limit" in r["reason"] or "side effect" in r["reason"] for r in res.values()))

    def test_request_settings_and_errors(self):
        s = [BY_ID["single/ticket-get"]]
        _, fake = play(ref_policy, s)
        self.assertEqual(fake.payloads[0]["temperature"], 0.0)
        self.assertEqual(fake.payloads[0]["tool_choice"], "auto")
        self.assertNotIn("chat_template_kwargs", fake.payloads[0])
        _, fake = play(ref_policy, s, thinking="off")
        self.assertEqual(fake.payloads[0]["chat_template_kwargs"], {"enable_thinking": False})
        res, _ = play(lambda s, step, m: {"text": "HD-2291 is op", "finish": "length"}, s)
        self.assertEqual(res[s[0].id]["counters"]["truncated"], 1)
        self.assertRegex(res[s[0].id]["reason"], r"^truncated: the final answer was cut off at max_tokens")
        # a transient outage is retried and leaves no trace; a lasting one is a request error, never a failed check
        pause, tc.time.sleep = tc.time.sleep, lambda seconds: None
        try:
            fake = Fake(ref_policy, outages=2)
            res = tc.run_scenario(s[0], cfg(fake.url, retries=2))
            self.assertEqual((res["pass"], res["error"], fake.outages), (True, False, 0))
            fake.outages = 3
            res = tc.run_scenario(s[0], cfg(fake.url, retries=2))
            self.assertEqual((res["pass"], res["error"]), (False, True))
            self.assertIn("request failed: RuntimeError: HTTP 503", res["reason"])
            fake.close()
        finally:
            tc.time.sleep = pause
        res, _ = play(lambda sc, step, m: {"message": {"content": None}}, s)  # a turn with nothing in it is the model's failure
        self.assertEqual((res[s[0].id]["error"], res[s[0].id]["reason"][:12]), (False, "empty answer"))

        def broken(s, step, m):
            raise RuntimeError("boom")
        res, fake = play(broken, s)
        self.assertTrue(res[s[0].id]["error"] and not res[s[0].id]["pass"])
        self.assertIn("request failed: RuntimeError: HTTP 400", res[s[0].id]["reason"])
        res = tc.run_scenario(s[0], cfg("http://127.0.0.1:9", timeout=2))  # nothing listens on the discard port
        self.assertTrue(res["error"] and "request failed" in res["reason"])


class CommandLine(unittest.TestCase):
    def cli(self, *args, ok=True):
        p = subprocess.run([sys.executable, os.path.join(HERE, "toolcall.py"), *args], capture_output=True, text=True, timeout=300)
        self.assertEqual(p.returncode == 0, ok, p.stdout + p.stderr)
        return p.stdout + p.stderr

    def test_run_repeat_limit_and_compare(self):
        flaky = {"n": 0}

        def sometimes(s, step, m):  # passes the first time, calls the wrong ticket on later repeats
            if s.id == "single/ticket-get" and step == 0:
                flaky["n"] += 1
                if flaky["n"] > 1:
                    return [("ticket_get", {"ticket_id": "HD-2219"})]
            return ref_policy(s, step, m)

        wrong = scripted({w[0]: w[1] for w in reversed(WRONG) if w[0] in ("abstain/arithmetic", "chain/reply", "schema/invented-tool")}, sometimes)
        with tempfile.TemporaryDirectory() as d:
            good, bad = Fake(ref_policy), Fake(wrong)
            try:
                out = self.cli("official", "--url", good.url, "--out", d, "--repeat", "2", "-c", "4")
                self.assertRegex(out, r"TOTAL\s+176/176\s+100\.0%  unstable 0  invalid_json 0  schema 0  hallucinated 0  unnecessary 0")
                self.assertEqual(len(re.findall(r"^(SINGLE|EXTRACT|ABSTAIN|CHAIN|PARALLEL|RECOVER|LONGCTX|SCHEMA) ", out, re.M)), 8)
                out = self.cli("int4", "--url", bad.url, "--out", d, "--repeat", "2", "--thinking", "off")
                self.assertRegex(out, r"FAIL abstain/arithmetic \(2/2\): called shell_exec where no tool call was wanted")
                self.assertRegex(out, r"FAIL single/ticket-get \(1/2\)")
                self.assertRegex(out, r"SINGLE\s+25/26\s+96\.2%  unstable 1 ")
                self.assertRegex(out, r"(?m)^PARALLEL\s+14/14 .* sequential 0$")
                self.assertRegex(out, r"ABSTAIN\s+32/34 .* unnecessary 2 ")
                self.assertRegex(out, r"SCHEMA\s+18/20 .* hallucinated 2 ")
                out = self.cli("quick", "--url", good.url, "--out", d, "--limit", "2")
                self.assertRegex(out, r"TOTAL\s+16/16 ")
                out = self.cli("some", "--url", good.url, "--out", d, "--only", "abstain,chain/reply")
                self.assertRegex(out, r"TOTAL\s+18/18 ")
            finally:
                good.close()
                bad.close()
            with open(os.path.join(d, "toolcall_official.json"), encoding="utf-8") as f:
                a = json.load(f)
            self.assertEqual((a["total"]["passed"], a["total"]["runs"], len(a["scenarios"]), a["settings"]["repeat"]), (176, 176, 88, 2))
            self.assertEqual(set(a["categories"]), set(tc.CATEGORIES))
            self.assertEqual(a["battery"], tc.BATTERY)
            self.assertGreater(a["prompt_tokens_before_user"], 4000)
            run = a["scenarios"][0]["runs"][0]
            self.assertEqual(set(run["counters"]), set(tc.COUNTERS))
            self.assertEqual(run["calls"][0]["arguments"], {"path": "config/deploy.yaml"})
            out = self.cli("compare", os.path.join(d, "toolcall_official.json"), os.path.join(d, "toolcall_int4.json"))
            self.assertRegex(out, r"WARNING: settings differ: thinking default vs off")
            self.assertRegex(out, r"ABSTAIN  A  34/34  100\.0%   B  32/34   94\.1%   delta   -5\.9 pts .*unnecessary 0->2")
            self.assertRegex(out, r"TOTAL    A 176/176 100\.0%   B 169/176\s+96\.0%   delta   -4\.0 pts")
            self.assertRegex(out, r"UNSTABLE single/ticket-get: A 2/2 -> B 1/2  \(B failed: ticket_get: argument ticket_id")
            self.assertRegex(out, r"SINGLE   A  26/26  100\.0%   B  25/26   96\.2%   delta   -3\.8 pts   unstable 0->1 .* leaked 0->0  truncated 0->0 ")
            self.assertNotIn("WARNING: request errors", out)
            self.assertRegex(out, r"FLIP chain/reply: A 2/2 -> B 0/2")
            self.assertRegex(out, r"FLIP schema/invented-tool: A 2/2 -> B 0/2  \(B failed: schema fidelity: ticket_escalate: unknown tool")
            self.assertRegex(out, r"3 scenario\(s\) flipped \(always pass on one side, never on the other\); 1 differ only in how often they pass; "
                                  r"0 fail on both sides")
            out = self.cli("compare", os.path.join(d, "toolcall_official.json"), os.path.join(d, "toolcall_quick.json"))
            self.assertRegex(out, r"WARNING: 88 vs 16 scenarios, 16 in common")
            self.assertRegex(out, r"0 scenario\(s\) flipped")
            # a dead endpoint is an invalid run, not a score of zero
            out = self.cli("dead", "--url", "http://127.0.0.1:9", "--model", "x", "--out", d, "--limit", "1", "--timeout", "2", "--retries", "0", ok=False)
            self.assertIn("not a valid measurement", out)
            self.assertRegex(out, r"TOTAL\s+0/0 .* REQUEST ERRORS 8")
            out = self.cli("dead", "--url", "http://127.0.0.1:9", "--out", d, "--timeout", "2", ok=False)
            self.assertRegex(out, r"^cannot read http://127\.0\.0\.1:9/v1/models")
            self.assertNotIn("Traceback", out)

            # compare: request errors are not failures, a truncated or sequential run is named, old or foreign files are refused
            def variant(name, edit):
                x = json.loads(json.dumps(a))
                edit({sc["id"]: sc for sc in x["scenarios"]}, x)
                path = os.path.join(d, name)
                with open(path, "w", encoding="utf-8") as f:
                    json.dump(x, f)
                return path

            def errors(by_id, x):
                by_id["single/git-log"]["runs"][1].update({"pass": False, "error": True, "reason": "request failed: RuntimeError: HTTP 502"})
                for r in by_id["chain/reply"]["runs"]:
                    r.update({"pass": False, "error": True, "reason": "request failed: timeout"})
            out = self.cli("compare", os.path.join(d, "toolcall_official.json"), variant("errors.json", errors))
            self.assertRegex(out, r"WARNING: request errors: A 0 run\(s\), B 3 run\(s\)")
            self.assertRegex(out, r"WARNING: 1 scenario\(s\) have no valid run on one side and are left out: chain/reply")
            self.assertRegex(out, r"SINGLE   A  26/26  100\.0%   B  25/25  100\.0%   delta   \+0\.0 pts")
            self.assertRegex(out, r"0 scenario\(s\) flipped .*; 0 differ only in how often they pass")
            self.assertNotRegex(out, r"FLIP|UNSTABLE")

            def style(by_id, x):
                x["settings"]["seed"] = 7
                for r in by_id["parallel/two-files"]["runs"]:
                    r.update({"pass": False, "sequential": True, "reason": "the independent calls were not issued in the same turn"})
                r = by_id["abstain/thanks"]["runs"][0]
                r.update({"pass": False, "reason": "truncated: the final answer was cut off at max_tokens (4096)"})
                r["counters"]["truncated"] = 1
            out = self.cli("compare", os.path.join(d, "toolcall_official.json"), variant("style.json", style))
            self.assertRegex(out, r"WARNING: settings differ: seed 0 vs 7")
            self.assertRegex(out, r"PARALLEL A  14/14  100\.0%   B  12/14   85\.7%   delta  -14\.3 pts .* sequential 0->2")
            self.assertRegex(out, r"ABSTAIN .* truncated 0->1 ")
            self.assertRegex(out, r"FLIP parallel/two-files: A 2/2 -> B 0/2")
            self.assertRegex(out, r"UNSTABLE abstain/thanks: A 2/2 -> B 1/2  \(B failed: truncated")
            self.assertRegex(out, r"WARNING: turns cut off at max_tokens: A 0, B 1")
            self.assertRegex(out, r"NOTE: parallel scenarios failed only for issuing the right calls one per turn: A 0, B 2 run\(s\)")
            out = self.cli("compare", os.path.join(d, "toolcall_official.json"), variant("other.json", lambda by_id, x: x.update(battery="0" * 12)))
            self.assertRegex(out, r"WARNING: different battery versions")
            with open(os.path.join(d, "junk.json"), "w") as f:
                f.write('{"scenarios": [{"id": "x", "runs": [{"pass": true}]}]}')
            for bad in ("junk.json", "missing.json"):
                out = self.cli("compare", os.path.join(d, "toolcall_official.json"), os.path.join(d, bad), ok=False)
                self.assertRegex(out, r"^compare: cannot use .*" + bad)
                self.assertNotIn("Traceback", out)

    def test_bad_options_are_messages_not_tracebacks(self):
        for args, want in [(["--repeat", "0"], "--repeat must be at least 1"), (["-c", "0"], "--concurrency must be at least 1"),
                           (["--limit", "-1"], "--limit must be at least 0"), (["--retries", "-1"], "--retries must be at least 0")]:
            out = self.cli("x", "--url", "http://127.0.0.1:9", "--model", "m", *args, ok=False)
            self.assertIn(want, out)
            self.assertNotIn("Traceback", out)
        out = self.cli("x", "--url", "http://127.0.0.1:9", "--model", "m", "--only", "no-such-scenario", ok=False)
        self.assertIn("no scenario selected", out)

    def test_battery_id_covers_the_whole_file(self):
        with open(os.path.join(HERE, "toolcall.py"), "rb") as f:
            self.assertEqual(tc.BATTERY, hashlib.sha256(f.read()).hexdigest()[:12])

    def test_list(self):
        out = self.cli("list")
        self.assertIn("88 scenarios, 32 tools", out)

    def test_file_is_self_contained(self):
        with open(os.path.join(HERE, "toolcall.py"), encoding="utf-8") as f:
            src = f.read()
        mods = set(re.findall(r"^import (\w+)", src, re.M))
        self.assertLessEqual(mods, {"argparse", "copy", "datetime", "hashlib", "http", "json", "os", "posixpath", "random", "re", "shlex",
                                    "sys", "time", "urllib"})
        self.assertNotIn("18040/", src.replace("http://127.0.0.1:18040", ""))


if __name__ == "__main__":
    unittest.main()
