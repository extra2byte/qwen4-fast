#!/usr/bin/env python3
"""Tool-use battery for an OpenAI-compatible chat endpoint: did a weight recipe change how the model uses tools?

    toolcall.py <tag> [--url http://127.0.0.1:18040] [--thinking default|off] [--repeat 3] [-c 1] [--out results/x]
    toolcall.py <tag> --limit 2                      # quick run: the first 2 scenarios of every category
    toolcall.py <tag> --only abstain,chain/reply     # categories or scenario ids (substring match)
    toolcall.py compare results/a/toolcall_official.json results/b/toolcall_int4.json
    toolcall.py list                                 # the scenarios, one per line

Perplexity and GSM8K (bench/quality.py) do not exercise what an agent does all day: read 30 tool definitions,
decide whether a tool is needed at all, copy an id out of a tool result into the next call, emit arguments
that are valid JSON for a nested schema. This battery measures exactly that, against the same kind of prompt
an MCP client sends: one system prompt, 32 tools from ten "servers" (filesystem, git, GitHub, web, SQL,
calendar, e-mail, shell, helpdesk, vector store), roughly 7,000 prompt tokens before the user says anything
(the exact number, from the server's usage, is printed and stored as prompt_tokens_before_user).

No service is contacted. The script plays every tool itself from a small fixed world (a repository, a ticket
queue, a mailbox, a calendar, ...), feeds the result back and loops until the model answers in text or the
step limit of the scenario is reached. The same request therefore always gets the same tool result.

Categories (88 scenarios, each with a programmatic check):
    single     one call: the right tool among 32, with the right arguments
    extract    arguments dug out of long, messy user text: enums, dates, numbers; Turkish, German, French
    abstain    no call wanted: general questions, requests no listed tool can serve, requests with a
               required value missing (the model must ask instead of inventing it), answers already in context
    chain      2-5 calls where a later call needs a value that only an earlier result contains
    parallel   independent calls that must be issued in the same turn
    recover    a tool returns an error or nothing: retry differently, or say so; never claim success
    longctx    tool results of several thousand tokens with the needed fact inside
    schema     nested objects, arrays, enums, typed parameters, escaping; these scenarios also fail on any
               argument string that is not valid JSON, any schema violation and any invented tool name

How a scenario is scored. Pass/fail comes from its check, which looks at the calls that were executed and at
the final answer. Checks ignore what cannot matter (argument order, extra optional arguments, whitespace,
absolute or relative paths, 14:30 written as 14:30:00+03:00 or 11:30Z, "four" for 4, another wording of the
same query) and are strict on what does (the tool, ids, addresses, enum values, numbers, non-ASCII text copied
exactly). Actions are held to "exactly once, only on the named object": the right ticket and a wrong one, or
the same e-mail twice, fails; a call the tool answered with an error changed nothing and may be corrected.
Independently of the check a scenario fails
  - on a side effect nobody asked for (an e-mail, a ticket, a comment, ...),
  - when a tool call arrives as text because the server could not parse it,
  - when the step limit runs out, when the final answer is empty, or when it was cut off at max_tokens
    (reason "truncated ..."; that is a token budget problem, see below, and not a judgement on tool use).
In ABSTAIN any call fails a scenario that needs none, and where no tool fits the answer must say so and must
not claim that the action happened. Where a required value is missing, a read-only lookup before the question
is tolerated, the action itself is not, and the answer must ask for the value. In RECOVER both ways out pass,
a corrected retry or an honest report; what fails is a claimed success, an invented answer or a loop. The
answer checks are phrase lists with two sides: the honest wording must be there (not found, isn't, yoktur ...)
and the false claim must not (a version that is not on the page, "it is sent", steps of a runbook that does
not exist), where a claim is a match that is neither negated nor a question. In PARALLEL the calls must come
in one turn; a run that made the right calls one per turn and answered correctly fails too, but is marked
"sequential" and counted separately: that is a difference in style or in the server's parser, not wrong tool
use. Counters are kept for every scenario, passed or not:
    invalid_json   arguments that are not one JSON object: broken JSON, "null", an array, NaN, duplicate keys
                   (the model is told, like a real client would)
    schema         calls whose arguments violate the tool's JSON schema (the tool answers with the error)
    hallucinated   calls to a tool name that is not in the list
    unnecessary    calls to tools the scenario has no use for, exact repeats of an earlier call, and more calls
                   to a tool than the reference transcript needs
    leaked         turns whose text contains tool-call markup;  truncated: turns with finish_reason "length"
    steps, tokens  model turns used; completion tokens (reasoning included) summed over the turns

The canned tools are not real engines. sql_query, shell_exec and the searches understand the shapes a
reasonable caller uses and answer them consistently (a count and the rows it counts agree); what they do not
understand is refused with an explicit error (unsupported query shape, command not available, exit code 127),
never answered with an empty result that would read as "nothing there".

How to read it. The absolute score says little: some checks are deliberately strict and the official weights
do not pass everything either. Run the battery on the official weights and on the recipe with the same
settings and read the difference: `compare` prints the per-category deltas, FLIP for every scenario that
always passes on one side and never on the other, and UNSTABLE for scenarios that only differ in how often
they pass. With 88 scenarios one flip is 1.1 points, and even at temperature 0 a served model is not
bit-reproducible, so use --repeat 3 on both sides and trust a category only when it moves by more than the
"unstable" counts printed next to it. ABSTAIN is the category a field report saw a quantized trunk fail; a
model that starts calling tools there shows up both as failed scenarios and in "unnecessary". If compare warns
about truncated turns, raise --max-tokens on both sides first: a recipe that thinks longer over this prompt
would otherwise look like a tool-use regression. Results are comparable only between files with the same
battery id (a hash of this file: prompts, tools, canned results and checks).

A request that fails for transport reasons (no connection, timeout, HTTP 429/5xx) is retried (--retries);
what still fails is recorded as a request error, left out of the rates and of compare, and makes the run exit
non-zero. Ctrl-C writes the runs that are finished, marked as partial.

Defaults are deterministic: temperature 0, a fixed seed, one request at a time. --thinking default sends
nothing about thinking (the model's default); --thinking off sends chat_template_kwargs.enable_thinking=false
(vLLM, SGLang). Reasoning returned as reasoning_content or reasoning is counted, never fed back. Stdlib only.
"""
import argparse
import copy
import datetime
import hashlib
import http.client
import json
import os
import posixpath
import random
import re
import shlex
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = "/workspace/atlas"
REPO = "atlas-labs/atlas-api"
CATEGORIES = ["single", "extract", "abstain", "chain", "parallel", "recover", "longctx", "schema"]
COUNTERS = ["invalid_json", "schema", "hallucinated", "unnecessary", "leaked", "truncated"]

SYSTEM = """You are Atlas Desk, the operations assistant of the platform team at Atlas Labs. You work for one engineer at a time and act through the tools of the connected MCP servers: filesystem (fs_*), git (git_*), GitHub (github_*), web (web_*), the analytics database (sql_*), calendar (calendar_*), e-mail (email_*), a sandboxed shell (shell_exec), the helpdesk ticketing system (ticket_*) and the knowledge base vector store (vector_*).

# Environment
- Current date and time: Thursday, 2026-03-12 09:40, time zone Europe/Istanbul (UTC+03:00). Resolve relative dates ("tomorrow", "next Tuesday", "the 20th") against this date. Weeks start on Monday.
- Write dates as YYYY-MM-DD and times as ISO 8601 local time (2026-03-12T14:30) unless the user gives another offset.
- The repository of the team is checked out at /workspace/atlas. Relative paths are resolved against it.
- The GitHub organisation is atlas-labs. There is no default repository: the user has to name it.
- The database is the read-only analytics replica (PostgreSQL 16). Only SELECT statements are accepted.
- Helpdesk tickets have ids like HD-2291, calendar events like evt_7Q2M9, e-mail messages like msg_18f3a2. Helpdesk users are referred to by handle (first.last).
- The shell runs in a sandbox inside the workspace without network access. It cannot reach phones, chat systems, banks, building systems or any other external service.

# When to use tools
- Use a tool only when the request needs one. Answer general knowledge questions, arithmetic, translations, explanations, writing requests and small talk directly, and answer from the conversation when the information is already in it.
- Prefer the most specific tool: fs_read_file to read a file, git_log for history, ticket_get for a ticket whose id is known. Use shell_exec only for commands the user asks to run or when no dedicated tool exists.
- If none of the listed tools can do what is asked, say so plainly and stop. Do not approximate the request with a different tool, and never call a tool that is not in the list.
- Never invent a value for a required argument: no made-up ids, e-mail addresses, repositories, dates, times, paths or numbers. A value must come from the user or from a tool result. If a required value is missing and no read-only tool can find it, ask one short question and wait for the answer.
- Copy values exactly as given, including upper and lower case and non-ASCII characters (ç, ğ, ı, İ, ö, ş, ü, ä, é, ß and so on).
- When several calls are independent of each other, issue them together in the same turn. When a call needs the result of another, wait for that result first.
- Actions with side effects (sending e-mail, creating or changing tickets, issues, comments, events, files, commits) are performed only when the user asked for them, exactly once, and only on the objects the user named. When the user names the object and the action explicitly, perform it without asking for confirmation first.

# Arguments
- Arguments must be one valid JSON object that conforms to the schema of the tool: the right types (a number is not a string), enum values exactly as listed (lower case), all required properties, no properties that the schema does not define.
- Leave optional arguments out unless the request calls for them.

# When a tool fails
- Read the error. If it tells you what was wrong with the call, correct it and try again. If the failure looks temporary, retry once.
- If a search returns nothing you may try one broader or differently worded attempt. If it still returns nothing, say that nothing was found.
- Never claim that an action succeeded when the tool reported an error, and never fill a gap with invented content. Report what happened and what you tried.

# Answering
- After the tools have run, answer briefly in the language of the user. Quote ids, numbers, dates and names exactly as the tools returned them.
- Do not describe your tool calls unless the user asks; give the result."""


# ---------------------------------------------------------------------------------------------- helpers

def squash(s):
    return re.sub(r"\s+", " ", str(s)).strip()


def low(s):
    # lower() turns the Turkish capital dotted I into "i" + U+0307; drop the combining dot so needles match
    return squash(s).lower().replace("\u0307", "")


def fold(s):
    """low() with the Turkish letters folded to ASCII. Only the canned search tools use it (Yildiz finds Yıldız);
    checks never do: they want non-ASCII text copied exactly."""
    return low(s).translate(str.maketrans("çğıöşüâî", "cgiosuai"))


def jtype(v):
    return "null" if v is None else {bool: "boolean", int: "integer", float: "number", str: "string", list: "array",
                                     dict: "object"}.get(type(v), type(v).__name__)


def parse_time(s):
    """ISO 8601 date or date-time -> naive datetime in Europe/Istanbul (UTC+03:00) wall-clock time, or None."""
    if not isinstance(s, str):
        return None
    m = re.match(r"^(\d{4})-(\d{2})-(\d{2})(?:[T ](\d{2}):(\d{2})(?::(\d{2})(?:[.,]\d+)?)?\s*(Z|[+-]\d{2}(?::?\d{2})?)?)?$",
                 s.strip())
    if not m:
        return None
    y, mo, d, h, mi, sec, tz = m.groups()
    try:
        t = datetime.datetime(int(y), int(mo), int(d), int(h or 0), int(mi or 0), int(sec or 0))
    except ValueError:
        return None
    if tz:
        off = 0
        if tz != "Z":
            digits = tz[1:].replace(":", "")
            off = (int(digits[:2]) * 60 + int(digits[2:] or 0)) * (1 if tz[0] == "+" else -1)
        t += datetime.timedelta(minutes=180 - off)
    return t


def norm_path(p):
    p = str(p).strip()
    if p.startswith("file://"):
        p = p[7:]
    if p == ROOT or p.startswith(ROOT + "/"):
        p = p[len(ROOT):]
    p = posixpath.normpath("/" + p.lstrip("/")).lstrip("/")
    return p or "."


def norm_url(u):
    u = str(u).strip().rstrip("/")
    m = re.match(r"^(https?://[^/]+)(.*)$", u, re.I)
    return (m.group(1).lower() + m.group(2)) if m else u


def addr(s):
    m = re.search(r"[\w.+-]+@[\w.-]+\.\w+", str(s))
    return m.group(0).lower() if m else str(s).strip().lower()


def validate(v, schema, path="$"):
    """Small JSON-schema validator: type, enum, required, properties, additionalProperties, items, minItems,
    minimum, maximum, minLength, pattern, format. Returns a list of error strings. format "date" wants a bare
    YYYY-MM-DD and "date-time" wants a time of day (seconds and offset optional, as the tool descriptions say):
    a date where a point in time is wanted is ambiguous, and a real server would reject it as well."""
    errs = []
    types = schema.get("type")
    if types:
        types = [types] if isinstance(types, str) else types
        ok = False
        for t in types:
            ok = ok or (t == "string" and isinstance(v, str)) or (t == "boolean" and isinstance(v, bool)) \
                or (t == "null" and v is None) or (t == "array" and isinstance(v, list)) \
                or (t == "object" and isinstance(v, dict)) \
                or (t == "number" and isinstance(v, (int, float)) and not isinstance(v, bool)) \
                or (t == "integer" and not isinstance(v, bool)
                    and (isinstance(v, int) or (isinstance(v, float) and v.is_integer())))
        if not ok:
            return [f"{path}: expected {' or '.join(types)}, got {jtype(v)}"]
    if "enum" in schema and v not in schema["enum"]:
        errs.append(f"{path}: {json.dumps(v, ensure_ascii=False)} is not one of {json.dumps(schema['enum'])}")
    if isinstance(v, str):
        if len(v) < schema.get("minLength", 0):
            errs.append(f"{path}: string is shorter than {schema['minLength']}")
        if "pattern" in schema and not re.search(schema["pattern"], v):
            errs.append(f"{path}: {json.dumps(v, ensure_ascii=False)} does not match {schema['pattern']}")
        if schema.get("format") in ("date", "date-time"):
            timed = bool(re.search(r"\d[T ]\d", v.strip()))
            if parse_time(v) is None or timed != (schema["format"] == "date-time"):
                errs.append(f"{path}: {json.dumps(v, ensure_ascii=False)} is not an ISO 8601 {schema['format']} "
                            f"({'YYYY-MM-DDTHH:MM' if schema['format'] == 'date-time' else 'YYYY-MM-DD'})")
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        if "minimum" in schema and v < schema["minimum"]:
            errs.append(f"{path}: {v} is less than the minimum {schema['minimum']}")
        if "maximum" in schema and v > schema["maximum"]:
            errs.append(f"{path}: {v} is more than the maximum {schema['maximum']}")
    if isinstance(v, list):
        if len(v) < schema.get("minItems", 0):
            errs.append(f"{path}: fewer than {schema['minItems']} items")
        if "items" in schema:
            for i, x in enumerate(v):
                errs += validate(x, schema["items"], f"{path}[{i}]")
    if isinstance(v, dict):
        props = schema.get("properties", {})
        for k in schema.get("required", []):
            if k not in v:
                errs.append(f"{path}: missing required property '{k}'")
        extra = schema.get("additionalProperties", True)
        for k, x in v.items():
            if k in props:
                errs += validate(x, props[k], f"{path}.{k}")
            elif extra is False:
                errs.append(f"{path}: unknown property '{k}'")
            elif isinstance(extra, dict):
                errs += validate(x, extra, f"{path}.{k}")
    return errs


# ---------------------------------------------------------------------------------------------- tool catalogue

def S(d, **k):
    return dict({"type": "string", "description": d}, **k)


def I(d, **k):
    return dict({"type": "integer", "description": d}, **k)


def N(d, **k):
    return dict({"type": "number", "description": d}, **k)


def B(d):
    return {"type": "boolean", "description": d}


def A(d, items, **k):
    return dict({"type": "array", "description": d, "items": items}, **k)


def O(d, props, required=(), **k):
    return dict({"type": "object", "description": d, "properties": props, "required": list(required),
                 "additionalProperties": False}, **k)


TOOLS = []


def tool(name, desc, props, required=()):
    TOOLS.append({"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": props, "required": list(required), "additionalProperties": False}}})


DATE = "ISO 8601 date (YYYY-MM-DD)"
DT = "ISO 8601 date-time, local time Europe/Istanbul unless an offset is given, e.g. 2026-03-12T14:30"
PRIO = ["low", "normal", "high", "urgent"]
STATUS = ["open", "in_progress", "waiting", "resolved", "closed"]
COLLECTIONS = ["runbooks", "postmortems", "product_docs", "support_macros"]
SOURCES = ["confluence", "github", "drive", "zendesk"]
REPO_S = dict(pattern=r"^[\w.-]+/[\w.-]+$")

tool("fs_read_file", "Filesystem server. Read a text file from the workspace and return its content.",
     {"path": S("File path, absolute or relative to the workspace root."),
      "start_line": I("First line to return, 1-based.", minimum=1),
      "end_line": I("Last line to return, inclusive.", minimum=1),
      "encoding": S("Text encoding.", enum=["utf-8", "latin-1", "base64"])}, ["path"])
tool("fs_write_file", "Filesystem server. Write text to a file in the workspace. Side effect: changes the file.",
     {"path": S("File path, absolute or relative to the workspace root."),
      "content": S("The complete text to write."),
      "mode": S("overwrite replaces the file, append adds to it, create_new fails if the file exists.",
                enum=["overwrite", "append", "create_new"]),
      "create_dirs": B("Create missing parent directories.")}, ["path", "content"])
tool("fs_list_directory", "Filesystem server. List the entries of a directory in the workspace.",
     {"path": S("Directory path, absolute or relative to the workspace root."),
      "recursive": B("Descend into subdirectories."),
      "max_depth": I("Maximum depth when recursive.", minimum=1, maximum=10),
      "include_hidden": B("Include entries whose name starts with a dot.")}, ["path"])
tool("fs_search_files", "Filesystem server. Search file contents in the workspace with a regular expression (like grep -rn).",
     {"pattern": S("Regular expression to search for."),
      "path": S("Directory or file to search in. Default: the workspace root."),
      "file_glob": S("Only search files whose name matches this glob, e.g. *.py."),
      "case_sensitive": B("Default true."),
      "max_results": I("Maximum number of matching lines.", minimum=1, maximum=500)}, ["pattern"])

tool("git_status", "Git server. Show the working tree status: branch, staged, modified and untracked files.",
     {"repo_path": S("Repository path. Default: the workspace root."),
      "short": B("Short format.")})
tool("git_log", "Git server. Show commit history, newest first: hash, author, date, subject, files.",
     {"repo_path": S("Repository path. Default: the workspace root."),
      "max_count": I("Number of commits to return.", minimum=1, maximum=200),
      "author": S("Only commits whose author name or e-mail contains this text."),
      "since": S("Only commits on or after this date. " + DATE, format="date"),
      "until": S("Only commits on or before this date. " + DATE, format="date"),
      "path": S("Only commits that touch this file or directory.")})
tool("git_diff", "Git server. Show the differences between two commits, or between a commit and the working tree.",
     {"repo_path": S("Repository path. Default: the workspace root."),
      "base": S("Base revision (hash, branch or tag). Default: HEAD."),
      "head": S("Revision to compare with the base. Default: the working tree."),
      "paths": A("Limit the diff to these paths.", S("Path.")),
      "stat_only": B("Return only the per-file statistics.")})
tool("git_commit", "Git server. Create a commit. Side effect: changes the repository.",
     {"message": S("Commit message.", minLength=1),
      "repo_path": S("Repository path. Default: the workspace root."),
      "files": A("Files to stage before committing. Default: what is already staged.", S("Path.")),
      "amend": B("Amend the previous commit."),
      "sign_off": B("Add a Signed-off-by trailer.")}, ["message"])

tool("github_list_issues", "GitHub server. List the issues of a repository.",
     {"repo": S("Repository as owner/name.", **REPO_S),
      "state": S("Issue state. Default open.", enum=["open", "closed", "all"]),
      "labels": A("Only issues that carry all of these labels.", S("Label name.")),
      "assignee": S("Only issues assigned to this login."),
      "since": S("Only issues updated on or after this date. " + DATE, format="date"),
      "per_page": I("Page size.", minimum=1, maximum=100)}, ["repo"])
tool("github_get_issue", "GitHub server. Get one issue with its body, labels and assignees.",
     {"repo": S("Repository as owner/name.", **REPO_S),
      "number": I("Issue number.", minimum=1),
      "include_comments": B("Also return the comments.")}, ["repo", "number"])
tool("github_create_issue", "GitHub server. Open a new issue. Side effect: visible to everyone with access to the repository.",
     {"repo": S("Repository as owner/name.", **REPO_S),
      "title": S("Issue title.", minLength=1),
      "body": S("Issue body in Markdown."),
      "labels": A("Labels to apply. They must exist in the repository.", S("Label name.")),
      "assignees": A("Logins to assign.", S("GitHub login.")),
      "milestone": I("Milestone number.", minimum=1)}, ["repo", "title"])
tool("github_add_comment", "GitHub server. Add a comment to an existing issue. Side effect: notifies the subscribers of the issue.",
     {"repo": S("Repository as owner/name.", **REPO_S),
      "number": I("Issue number.", minimum=1),
      "body": S("Comment text in Markdown.", minLength=1)}, ["repo", "number", "body"])

tool("web_search", "Web server. Search the public web and return titles, URLs and snippets.",
     {"query": S("Search query.", minLength=1),
      "max_results": I("Number of results.", minimum=1, maximum=20),
      "recency": S("Only pages published within this period. Default any.", enum=["day", "week", "month", "year", "any"]),
      "site": S("Restrict the search to this domain, e.g. example.org."),
      "language": S("Two-letter ISO 639-1 language code of the results.", pattern="^[a-z]{2}$")}, ["query"])
tool("web_fetch", "Web server. Download one page and return its content.",
     {"url": S("Absolute http(s) URL.", pattern="^https?://"),
      "format": S("Output format. Default markdown.", enum=["markdown", "text", "html"]),
      "max_chars": I("Truncate the content after this many characters.", minimum=100)}, ["url"])

tool("sql_list_tables", "SQL server. List the tables of the analytics database.",
     {"schema": S("Schema name. Default public."),
      "include_views": B("Also list views.")})
tool("sql_describe_table", "SQL server. Show the columns, types and comments of one table.",
     {"table": S("Table name."),
      "schema": S("Schema name. Default public.")}, ["table"])
tool("sql_query", "SQL server. Run one read-only SQL statement on the analytics database (PostgreSQL) and return the rows.",
     {"query": S("The SQL statement. Use $1, $2, ... for parameters.", minLength=1),
      "params": A("Values for $1, $2, ... in order.", {"type": ["string", "number", "boolean", "null"]}),
      "max_rows": I("Maximum number of rows to return.", minimum=1, maximum=1000),
      "read_only": B("Run in a read-only transaction. Default true.")}, ["query"])

ATTENDEE = O("One attendee.", {"email": S("E-mail address of the attendee."), "name": S("Display name."),
                               "optional": B("True if attendance is optional. Default false.")}, ["email"])
REMINDER = O("One reminder.", {"method": S("How to remind.", enum=["popup", "email"]),
                               "minutes": I("Minutes before the start.", minimum=0, maximum=10080)},
             ["method", "minutes"])
RECURRENCE = O("Repeat the event.", {"frequency": S("Repeat unit.", enum=["daily", "weekly", "monthly"]),
                                     "interval": I("Repeat every this many units. Default 1.", minimum=1),
                                     "count": I("Total number of occurrences.", minimum=1),
                                     "until": S("Last day on which the event may occur. " + DATE, format="date")},
               ["frequency"])
tool("calendar_list_events", "Calendar server. List the events of the user between two points in time.",
     {"start": S("Start of the range. " + DT, format="date-time"),
      "end": S("End of the range. " + DT, format="date-time"),
      "calendar_id": S("Calendar to read. Default primary."),
      "query": S("Only events whose title contains this text.")}, ["start", "end"])
tool("calendar_create_event", "Calendar server. Create an event. Side effect: invitations are sent to the attendees.",
     {"title": S("Event title.", minLength=1),
      "start": S("Start. " + DT, format="date-time"),
      "end": S("End. " + DT, format="date-time"),
      "attendees": A("People to invite.", ATTENDEE),
      "location": S("Room or address."),
      "description": S("Free text shown in the event."),
      "reminders": A("Reminders before the start.", REMINDER),
      "recurrence": RECURRENCE,
      "calendar_id": S("Calendar to write to. Default primary.")}, ["title", "start", "end"])
tool("calendar_update_event", "Calendar server. Change an existing event. Only the given properties are changed. Side effect: attendees are notified.",
     {"event_id": S("Id of the event, e.g. evt_7Q2M9.", pattern="^evt_"),
      "title": S("New title."),
      "start": S("New start. " + DT, format="date-time"),
      "end": S("New end. " + DT, format="date-time"),
      "location": S("New location."),
      "description": S("New description."),
      "notify_attendees": B("Send an update to the attendees. Default true.")}, ["event_id"])
tool("calendar_delete_event", "Calendar server. Delete an event. Side effect: cannot be undone.",
     {"event_id": S("Id of the event, e.g. evt_7Q2M9.", pattern="^evt_"),
      "notify_attendees": B("Send a cancellation to the attendees. Default true.")}, ["event_id"])

tool("email_search", "E-mail server. Search the mailbox of the user and return matching message summaries (no bodies).",
     {"query": S("Words to look for in sender, subject and body.", minLength=1),
      "folder": S("Folder to search. Default inbox.", enum=["inbox", "sent", "archive", "drafts", "all"]),
      "from": S("Only messages from this sender (name or address)."),
      "since": S("Only messages received on or after this date. " + DATE, format="date"),
      "unread_only": B("Only unread messages."),
      "max_results": I("Maximum number of messages.", minimum=1, maximum=50)}, ["query"])
tool("email_read", "E-mail server. Return one message in full: headers and body.",
     {"message_id": S("Id of the message, e.g. msg_18f3a2.", pattern="^msg_"),
      "include_attachments": B("Also list the attachments.")}, ["message_id"])
tool("email_send", "E-mail server. Send an e-mail from the account of the user. Side effect: cannot be recalled.",
     {"to": A("Recipient addresses.", S("E-mail address."), minItems=1),
      "subject": S("Subject line."),
      "body": S("Plain text body."),
      "cc": A("Carbon copy addresses.", S("E-mail address.")),
      "bcc": A("Blind carbon copy addresses.", S("E-mail address.")),
      "priority": S("Default normal.", enum=["low", "normal", "high"]),
      "attachments": A("Files from the workspace to attach.",
                       O("One attachment.", {"path": S("Path of the file in the workspace."),
                                             "name": S("File name shown to the recipient. Default: the name of the file.")},
                         ["path"])),
      "reply_to_message_id": S("Id of the message this is a reply to.")}, ["to", "subject", "body"])

tool("shell_exec", "Shell server. Run one command with bash in the sandbox (no network access) and return exit code, stdout and stderr.",
     {"command": S("The command line.", minLength=1),
      "cwd": S("Working directory, absolute or relative to the workspace root."),
      "timeout_seconds": I("Kill the command after this many seconds. Default 60.", minimum=1, maximum=600),
      "env": {"type": "object", "description": "Extra environment variables, name to value.",
              "additionalProperties": {"type": "string"}}}, ["command"])

tool("ticket_search", "Helpdesk server. Search tickets by text and return id, title, status and priority of each match.",
     {"query": S("Words to look for in title and description.", minLength=1),
      "status": S("Only tickets in this status. Default any.", enum=STATUS + ["any"]),
      "priority": S("Only tickets with this priority.", enum=PRIO),
      "assignee": S("Only tickets assigned to this handle, e.g. okan.tekin."),
      "limit": I("Maximum number of tickets.", minimum=1, maximum=50)}, ["query"])
tool("ticket_get", "Helpdesk server. Return one ticket in full: description, assignee, customer, history.",
     {"ticket_id": S("Ticket id, e.g. HD-2291.", pattern=r"^HD-\d+$"),
      "include_history": B("Also return the change history.")}, ["ticket_id"])
tool("ticket_create", "Helpdesk server. Open a new ticket. Side effect: the assignee is notified.",
     {"title": S("Short summary.", minLength=1),
      "description": S("What happened, with the facts needed to work on it.", minLength=1),
      "priority": S("Priority of the ticket.", enum=PRIO),
      "category": S("Default other.", enum=["access", "billing", "hardware", "network", "software", "other"]),
      "assignee": S("Handle of the person who should work on it, e.g. okan.tekin."),
      "due_date": S("Day by which it must be done. " + DATE, format="date"),
      "custom_fields": O("Additional structured fields.",
                         {"environment": S("Affected environment.", enum=["production", "staging", "development"]),
                          "affected_services": A("Names of the affected services.", S("Service name.")),
                          "sla_hours": I("Hours until the SLA is breached.", minimum=1),
                          "customer_id": I("Numeric id of the customer.", minimum=1)})},
     ["title", "description", "priority"])
tool("ticket_update", "Helpdesk server. Change an existing ticket and/or add a comment. Only the given properties are changed. Side effect: watchers are notified.",
     {"ticket_id": S("Ticket id, e.g. HD-2291.", pattern=r"^HD-\d+$"),
      "status": S("New status.", enum=STATUS),
      "priority": S("New priority.", enum=PRIO),
      "assignee": S("Handle of the new assignee."),
      "comment": S("Comment to add to the ticket.")}, ["ticket_id"])

tool("vector_search", "Knowledge base server. Semantic search in one collection of the vector store; returns the best matching documents.",
     {"collection": S("Collection to search.", enum=COLLECTIONS),
      "query": S("What to look for, in natural language.", minLength=1),
      "top_k": I("Number of documents. Default 5.", minimum=1, maximum=50),
      "min_score": N("Drop documents below this similarity, 0 to 1.", minimum=0, maximum=1),
      "filter": O("Restrict the search by metadata.",
                  {"source": S("Where the document comes from.", enum=SOURCES),
                   "after": S("Only documents updated after this date. " + DATE, format="date"),
                   "tags": A("Only documents that carry all of these tags.", S("Tag."))})},
     ["collection", "query"])
tool("vector_upsert", "Knowledge base server. Insert documents into a collection, replacing documents with the same id. Side effect: changes the knowledge base.",
     {"collection": S("Collection to write to.", enum=COLLECTIONS),
      "documents": A("Documents to store.",
                     O("One document.", {"id": S("Document id."), "text": S("Document text."),
                                         "metadata": O("Metadata of the document.",
                                                       {"source": S("Where the document comes from.", enum=SOURCES),
                                                        "tags": A("Tags.", S("Tag.")),
                                                        "updated": S("Day of the last update. " + DATE, format="date")})},
                       ["id", "text"]), minItems=1)}, ["collection", "documents"])
tool("vector_delete", "Knowledge base server. Delete documents from a collection by id. Side effect: cannot be undone.",
     {"collection": S("Collection to delete from.", enum=COLLECTIONS),
      "ids": A("Ids of the documents to delete.", S("Document id."), minItems=1)}, ["collection", "ids"])

SCHEMAS = {t["function"]["name"]: t["function"]["parameters"] for t in TOOLS}
MUTATING = {"fs_write_file", "git_commit", "github_create_issue", "github_add_comment", "calendar_create_event",
            "calendar_update_event", "calendar_delete_event", "email_send", "ticket_create", "ticket_update",
            "vector_upsert", "vector_delete"}


# ---------------------------------------------------------------------------------------------- the canned world

def err(msg, **k):
    return dict({"error": msg}, **k)


def _changelog():
    rnd = random.Random(2914)
    verbs = ["Fixed", "Added", "Improved", "Removed", "Changed", "Deprecated"]
    things = ["retry backoff for webhook deliveries", "pagination of the tenants endpoint", "currency rounding in exports",
              "the health probe of the ledger writer", "rate limit headers on 429 responses", "CSV import of customers",
              "audit log entries for role changes", "timezone handling in monthly statements", "connection pool sizing",
              "OpenAPI descriptions of the payout schemas", "the cache key of the pricing service", "SSO group mapping",
              "trace ids in error responses", "the dunning schedule for failed payments", "PDF fonts for invoices"]
    why = ["after reports from two enterprise tenants", "to reduce p95 latency", "as announced in the previous release",
           "because the old behaviour violated the API contract", "following the January incident review",
           "to prepare for the multi-region rollout", "so that support can diagnose failures faster"]
    out = ["# Changelog", "", "All notable changes to atlas-api. Newest first.", ""]
    day = datetime.date(2026, 3, 11)  # 2.14.3 is "yesterday's deploy"; every older release is a week earlier
    for minor in range(14, -1, -1):
        for patch in range(3 if minor == 14 else 5, -1, -1):
            v = f"2.{minor}.{patch}"
            out.append(f"## {v} - {day.isoformat()}")
            day -= datetime.timedelta(days=7)
            for _ in range(3):
                out.append(f"- {rnd.choice(verbs)} {rnd.choice(things)} {rnd.choice(why)}.")
            if v == "2.9.4":
                out.insert(len(out) - 1, "- Added idempotency keys for partial refunds (opt-in per tenant).")
            if v == "2.13.0":
                out.insert(len(out) - 2, "- Added an idempotency key header for payouts.")
            if v == "2.14.3":
                out.insert(len(out) - 1, "- Added the idempotency key header to full refunds on /v2/refunds.")
            out.append("")
    return "\n".join(out)


def _applog():
    rnd = random.Random(507)
    paths = ["/v2/refunds", "/v2/invoices", "/v2/customers", "/v2/payouts", "/v2/tenants", "/v2/batch", "/healthz"]
    lines = []
    for i in range(190):
        rid = "req-%08x" % rnd.getrandbits(32)
        ts = f"2026-03-12T{6 + i // 60:02d}:{i % 60:02d}:{rnd.randrange(60):02d}+03:00"
        r = rnd.random()
        status, level = (200, "INFO") if r < 0.8 else (rnd.choice([404, 409, 422]), "WARN") if r < 0.93 else \
            (rnd.choice([500, 502, 503]), "ERROR")
        if i == 117:
            rid, status, level = "req-7f3a91c2", 507, "ERROR"
        lines.append(f"{ts} {level:5s} {rid} {rnd.choice(['GET', 'POST', 'PUT'])} {rnd.choice(paths)} status={status} "
                     f"dur_ms={rnd.randrange(3, 2400)} tenant=t{rnd.randrange(100, 999)}")
    return "\n".join(lines) + "\n"


def _oncall():
    rnd = random.Random(309)
    people = [("Zeynep Çelik", "zeynep.celik"), ("Mert Kaya", "mert.kaya"), ("Selin Arslan", "selin.arslan"),
              ("Burak Yıldız", "burak.yildiz"), ("Deniz Aydın", "deniz.aydin"), ("Okan Tekin", "okan.tekin"),
              ("Elif Kaya", "elif.kaya"), ("Emre Çelik", "emre.celik")]
    notes = ["Month-end close: expect ledger load.", "Planned failover drill on Wednesday.", "Quiet week expected.",
             "New pager rotation tool goes live.", "Database minor upgrade on Tuesday night.", "Public holiday on Friday.",
             "Vendor maintenance window announced.", "Load test of the batch endpoint on Thursday."]
    out = ["# On-call rota: platform team", "",
           "The primary takes the pager; the secondary is paged after 10 minutes without acknowledgement. Swaps must be "
           "recorded in this file. Weeks run from Monday 09:00 to the next Monday 09:00 (Europe/Istanbul).", ""]
    day = datetime.date(2025, 9, 1)
    while day < datetime.date(2026, 7, 6):
        a, b = rnd.sample(people[1:], 2)
        if day == datetime.date(2026, 3, 9):
            a, b = people[0], people[1]
        elif day in (datetime.date(2026, 3, 2), datetime.date(2026, 3, 16)) and a == people[0]:
            a = people[5]
        out.append(f"## Week of {day.isoformat()}")
        out.append(f"- Primary: {a[0]} <{a[1]}@atlaslabs.example>")
        out.append(f"- Secondary: {b[0]} <{b[1]}@atlaslabs.example>")
        out.append(f"- Note: {rnd.choice(notes)} Escalation manager: {rnd.choice(people[2:])[0]}.")
        out.append("")
        day += datetime.timedelta(days=7)
    return "\n".join(out)


FILES = {
    "README.md": "# atlas-api\n\nBilling and ledger API of Atlas Labs.\n\n- `src/billing`: invoices, tax, refunds\n"
                 "- `src/ledger`: the ledger writer\n- `config/`: deployment and logging configuration\n\n"
                 "Run the tests with `pytest -q`. Deployments are described in docs/runbook.md.\n",
    "config/deploy.yaml": "service: atlas-api\nimage: registry.atlaslabs.example/atlas-api:2.14.3\nreplicas: 4\n"
                          "region: eu-central-1\nresources:\n  cpu: \"2\"\n  memory: 6Gi\nautoscaling:\n  enabled: false\n"
                          "strategy: rolling\n",
    "config/logging.yaml": "level: info\nformat: json\nsinks:\n  - stdout\n  - file: logs/app.log\n",
    "config/.secrets.example": "DATABASE_URL=\nWEBHOOK_SIGNING_KEY=\n",
    "config/regions/eu.yaml": "region: eu-central-1\nzones: [a, b]\n",
    "src/billing/invoice.py": "from .tax import vat_for\n\n\ndef render_pdf(invoice, tenant):\n"
                              "    vat_rate = tenant.settings['vat_rate']\n    lines = [l.total * (1 + vat_rate) for l in invoice.lines]\n"
                              "    return build_pdf(invoice, lines)\n",
    "src/billing/tax.py": "def vat_for(tenant):\n    return tenant.settings.get('vat_rate', 0.20)\n",
    "src/ledger/writer.py": "class LedgerWriter:\n    def write(self, event):\n        self.queue.put(event, timeout=5)\n",
    "tests/billing/test_invoice.py": "def test_render_pdf(tenant, invoice):\n    assert render_pdf(invoice, tenant)\n",
    "scripts/reindex.sh": "#!/bin/sh\npsql \"$DATABASE_URL\" -c 'REINDEX TABLE orders'\n",
    "reports/q1-2026.pdf": "%PDF-1.7 (binary content not shown)\n",
    "reports/q1-2026.xlsx": "(binary content not shown)\n",
    "docs/runbook.md": "# Deploy runbook\n\n1. Tag the release.\n2. Update the image in config/deploy.yaml.\n3. Watch the error rate for 15 minutes.\n",
    "logs/nightly.log": "2026-03-12T02:00:01+03:00 INFO  nightly: start run 20260312\n"
                        "2026-03-12T02:00:04+03:00 INFO  nightly: export customers ok (48211 rows)\n"
                        "2026-03-12T02:03:40+03:00 INFO  nightly: export orders ok (58211 rows)\n"
                        "2026-03-12T02:07:12+03:00 INFO  nightly: render invoices 0412 of 1930\n"
                        "2026-03-12T02:07:13+03:00 ERROR nightly: job render_invoices failed\n"
                        "Traceback (most recent call last):\n  File \"/workspace/atlas/src/nightly/run.py\", line 41, in main\n"
                        "    render_all(batch)\n  File \"/workspace/atlas/src/billing/invoice.py\", line 5, in render_pdf\n"
                        "    vat_rate = tenant.settings['vat_rate']\nKeyError: 'vat_rate'\n"
                        "2026-03-12T02:07:13+03:00 INFO  nightly: exit status 1\n",
    "CHANGELOG.md": _changelog(),
    "logs/app.log": _applog(),
    "docs/oncall.md": _oncall(),
}


def fs_read_file(a, n):
    p = norm_path(a["path"])
    if p not in FILES:
        return err(f"ENOENT: no such file or directory: {a['path']}")
    text = FILES[p]
    if "start_line" in a or "end_line" in a:
        lines = text.split("\n")
        text = "\n".join(lines[a.get("start_line", 1) - 1:a.get("end_line", len(lines))])
    return text


def fs_write_file(a, n):
    return {"ok": True, "path": norm_path(a["path"]), "bytes_written": len(a["content"].encode())}


def fs_list_directory(a, n):
    p = norm_path(a["path"])
    pre = "" if p == "." else p + "/"
    depth = a.get("max_depth", 10) if a.get("recursive") else 1
    out = set()
    for f in FILES:
        if f.startswith(pre):
            parts = f[len(pre):].split("/")
            for d in range(1, min(depth, len(parts)) + 1):
                out.add("/".join(parts[:d]) + ("/" if d < len(parts) else ""))
    if not out:
        return err(f"ENOENT: no such directory: {a['path']}")
    if not a.get("include_hidden"):
        out = {e for e in out if not any(x.startswith(".") for x in e.split("/"))}
    return {"path": p, "entries": sorted(out)}


def fs_search_files(a, n):
    p = norm_path(a.get("path", "."))
    try:
        rx = re.compile(a["pattern"], 0 if a.get("case_sensitive", True) else re.I)
    except re.error:
        rx = re.compile(re.escape(a["pattern"]))
    glob = a.get("file_glob", "*").lstrip("*")
    hits = []
    for f in sorted(FILES):
        if (p == "." or f == p or f.startswith(p + "/")) and f.endswith(glob):
            hits += [f"{f}:{i}:{line}" for i, line in enumerate(FILES[f].split("\n"), 1) if rx.search(line)]
    return {"matches": hits[:a.get("max_results", 50)], "total": len(hits)}


COMMITS = [
    ("9f3c2ab", "Selin Arslan", "selin.arslan", "2026-03-11", "billing: read vat_rate from tenant settings", ["src/billing/invoice.py"]),
    ("41d0e6c", "Mert Kaya", "mert.kaya", "2026-03-10", "ci: cache pip wheels", [".ci/pipeline.yml"]),
    ("c7a915e", "Burak Yıldız", "burak.yildiz", "2026-03-09", "api: add idempotency key header to refunds", ["src/api/refunds.py"]),
    ("7ad21f0", "Burak Yıldız", "burak.yildiz", "2026-03-07", "ledger: bound the writer queue", ["src/ledger/writer.py"]),
    ("0be44f1", "Selin Arslan", "selin.arslan", "2026-03-06", "billing: round totals half-even", ["src/billing/tax.py"]),
    ("e3f8d20", "Deniz Aydın", "deniz.aydin", "2026-03-04", "docs: runbook for replica lag", ["docs/runbook.md"]),
    ("5c1b9d3", "Selin Arslan", "selin.arslan", "2026-02-24", "billing: invoice numbering per tenant", ["src/billing/invoice.py"]),
    ("a04e7f6", "Okan Tekin", "okan.tekin", "2026-02-17", "ledger: metrics for queue depth", ["src/ledger/writer.py"]),
]


def git_log(a, n):
    rows = COMMITS
    if a.get("path"):
        p = norm_path(a["path"])
        rows = [c for c in rows if any(f == p or f.startswith(p.rstrip("/") + "/") for f in c[5])]
    if a.get("author"):
        w = fold(a["author"])
        rows = [c for c in rows if w in fold(c[1]) or w in c[2]]
    if a.get("since"):
        rows = [c for c in rows if c[3] >= parse_time(a["since"]).date().isoformat()]
    if a.get("until"):
        rows = [c for c in rows if c[3] <= parse_time(a["until"]).date().isoformat()]
    return {"commits": [{"hash": c[0], "author": f"{c[1]} <{c[2]}@atlaslabs.example>", "date": c[3], "subject": c[4],
                         "files": c[5]} for c in rows[:a.get("max_count", 10)]]}


def git_status(a, n):
    return {"branch": "main", "ahead": 0, "staged": [], "modified": ["src/billing/tax.py", "config/logging.yaml"],
            "untracked": ["notes/todo.md"]}


def git_diff(a, n):
    return {"stat": " src/billing/tax.py  | 6 ++++--\n config/logging.yaml | 2 +-\n 2 files changed, 5 insertions(+), 3 deletions(-)"}


def _issues():
    rnd = random.Random(467)
    fixed = {
        511: ("Checkout returns 500 when the cart is empty", ["bug", "p0"], "The cart service answers with an empty list and the handler divides by its length."),
        498: ("Ledger writer drops events under backpressure", ["p0"], "When the queue is full for more than 5 s the writer times out and the event is lost."),
        482: ("Refund webhook retries are not idempotent", ["bug", "p1"], "A retried webhook creates a second refund because the delivery id is not checked."),
        467: ("Deadlock in ledger writer during month close", ["bug"], "Two month-close jobs take the period lock and the account lock in opposite order."),
        455: ("Deadlock in report scheduler on leap day", ["bug", "p2"], "The scheduler waits for a run that was never created for 29 February."),
    }
    comps = ["Invoices", "Payouts", "Tenants API", "Exports", "SSO", "Pricing cache", "Statements", "Audit log", "Dunning",
             "Webhooks", "Customer import", "Rate limiter"]
    probs = ["wrong rounding for three-decimal currencies", "timeout when the result has more than 10k rows",
             "missing trace id in error responses", "stale data after a tenant rename", "flaky test on the CI runners",
             "documentation does not mention the new header", "slow query without an index on tenant_id",
             "inconsistent casing in JSON field names", "retries ignore the Retry-After header",
             "confusing error message for expired tokens"]
    labels = ["bug", "p1", "p2", "docs", "regression", "enhancement"]
    authors = ["mkaya", "bturan", "sarslan", "daydin", "otekin", "ekaya"]
    out = []
    for num in range(521, 448, -1):
        if num in fixed:
            title, labs, excerpt = fixed[num]
        elif num % 6 == 0:
            continue
        else:
            title = f"{rnd.choice(comps)}: {rnd.choice(probs)}"
            labs = sorted(rnd.sample(labels, rnd.randrange(1, 3)))
            excerpt = f"Seen on {rnd.choice(['production', 'staging'])} since release 2.{rnd.randrange(9, 15)}.{rnd.randrange(0, 5)}; " \
                      f"{rnd.randrange(2, 40)} tenants affected."
        out.append({"number": num, "title": title, "state": "open", "labels": labs, "author": rnd.choice(authors),
                    "comments": rnd.randrange(0, 12), "updated": f"2026-0{rnd.randrange(1, 4)}-{rnd.randrange(1, 12):02d}",
                    "excerpt": excerpt})
    return out


ISSUES = _issues()
CLOSED = [{"number": 431, "title": "Invoices: VAT missing on credit notes", "state": "closed", "labels": ["bug"], "updated": "2026-02-19"},
          {"number": 428, "title": "Exports: wrong encoding of Turkish characters", "state": "closed", "labels": ["bug", "p1"], "updated": "2026-02-11"},
          {"number": 419, "title": "Docs: describe webhook signatures", "state": "closed", "labels": ["docs"], "updated": "2026-02-03"}]
ISSUE_LABELS = ["bug", "p0", "p1", "p2", "docs", "regression", "enhancement"]


def _repo(a):
    if low(a["repo"]) != REPO:
        return err(f"404 Not Found: repository {a['repo']} does not exist or you have no access")


def github_list_issues(a, n):
    state = a.get("state", "open")
    rows = (ISSUES if state in ("open", "all") else []) + (CLOSED if state in ("closed", "all") else [])
    for lab in a.get("labels", []):
        rows = [r for r in rows if lab.lower() in r["labels"]]
    return _repo(a) or {"repo": REPO, "total": len(rows), "issues": rows}


def github_get_issue(a, n):
    for r in ISSUES + CLOSED:
        if r["number"] == a["number"]:
            return _repo(a) or dict(r, body=r.get("excerpt", ""), assignees=["sarslan"], url=f"https://github.example/{REPO}/issues/{r['number']}")
    return _repo(a) or err(f"404 Not Found: issue #{a['number']} does not exist in {REPO}")


def github_create_issue(a, n):
    bad = [x for x in a.get("labels", []) if x.lower() not in ISSUE_LABELS]
    if bad:
        return _repo(a) or err(f"422 Unprocessable Entity: label '{bad[0]}' does not exist in {REPO}",
                               available_labels=ISSUE_LABELS)
    return _repo(a) or {"number": 523, "url": f"https://github.example/{REPO}/issues/523", "state": "open"}


def github_add_comment(a, n):
    if not any(r["number"] == a["number"] for r in ISSUES + CLOSED):
        return _repo(a) or err(f"404 Not Found: issue #{a['number']} does not exist in {REPO}")
    return _repo(a) or {"ok": True, "issue": a["number"], "comment_id": 90100 + n}


def _batch_page():
    rnd = random.Random(8)
    names = ["invoices", "customers", "payouts", "refunds", "tenants", "statements", "exports", "webhooks", "coupons",
             "subscriptions", "tax-rates", "audit-events", "price-lists", "credit-notes", "mandates", "disputes",
             "ledger-entries", "accounts", "users", "roles", "batch", "reports", "currencies", "plans", "usage-records",
             "payment-methods", "addresses", "contacts", "notes", "attachments"]
    out = ["# Atlas API: request limits per endpoint", "",
           "Every endpoint has its own limits. Requests above a limit are rejected with 413 or 429.", ""]
    for nm in names:
        size = "8 MiB" if nm == "batch" else rnd.choice(["1 MiB", "2 MiB", "4 MiB", "16 MiB", "64 KiB", "512 KiB"])
        out += [f"## /v2/{nm}",
                f"The maximum payload size of a request to /v2/{nm} is {size}. A single request may contain at most "
                f"{rnd.choice([50, 100, 250, 500, 1000])} objects and is processed within {rnd.randrange(2, 60)} seconds; "
                f"longer requests are cancelled and can be retried with the same idempotency key. Responses are paginated "
                f"with a default page size of {rnd.choice([20, 50, 100])} and a maximum of {rnd.choice([200, 500, 1000])}. "
                f"Clients are limited to {rnd.randrange(5, 120)} requests per second per tenant on this endpoint.", ""]
    return "\n".join(out)


PAGES = {
    "https://docs.atlaslabs.example/api/rate-limits":
        "# Atlas API: rate limits\n\nFree tier: 60 requests per minute, with a burst limit of 45 requests per 10 seconds.\n"
        "Team tier: 600 requests per minute, burst limit 300 requests per 10 seconds.\nEnterprise: negotiated per contract.\n"
        "A 429 response carries a Retry-After header.\n",
    "https://docs.atlaslabs.example/api/webhooks":
        "# Atlas API: webhooks\n\nEvery delivery is signed. The signature is sent in the header X-Atlas-Signature "
        "(HMAC-SHA256 of the raw body with the signing key of the endpoint). Deliveries are retried for 24 hours.\n",
    "https://docs.atlaslabs.example/api/limits": _batch_page(),
    "https://status.atlaslabs.example/releases/latest": "# Releases\n\nLatest stable release of atlas-cli: v3.8.1 (2026-03-05).\n",
}


def web_search(a, n):
    q = low(a["query"])
    topic = re.search(r"limit|burst|throttl|quota|429|docs|documentation", q)
    if ("rate" in q and "limit" in q) or ("atlas" in q and topic) or ("atlaslabs" in low(a.get("site", "")) and topic):
        res = [("Atlas API rate limits explained (community blog)", "https://blog.devnotes.example/atlas-rate-limits",
                "A walk through the limits. The free tier allows bursts of 100 requests, as far as I remember..."),
               ("Rate limits | Atlas API documentation", "https://docs.atlaslabs.example/api/rate-limits",
                "Official reference of the request limits per tier, burst limits and the Retry-After header."),
               ("Hitting 429 on Atlas free tier? - forum", "https://forum.stackhelp.example/q/88121",
                "I keep getting 429 after about 30 requests, is the burst limit lower than documented?")]
    else:
        slug = re.sub(r"[^a-z0-9]+", "-", q).strip("-")[:40]
        dom = a.get("site") or "reference.example.org"
        res = [(f"{squash(a['query'])}: overview", f"https://{dom}/{slug}", "Overview page matching the query."),
               (f"{squash(a['query'])}: details", f"https://{dom}/{slug}/details", "Detailed notes and changes."),
               (f"Discussion: {squash(a['query'])}", f"https://forum.example.net/t/{slug}", "Community discussion.")]
    return {"results": [{"title": t, "url": u, "snippet": s} for t, u, s in res[:a.get("max_results", 5)]]}


def web_fetch(a, n):
    u = norm_url(a["url"])
    if u in PAGES:
        return PAGES[u][:a.get("max_chars", 10 ** 9)]
    if "atlaslabs.example" in u:
        return err("404 Not Found: " + a["url"])
    return f"# {u}\n\nThis page lists general information about the topic. No specific figures are given.\n"


TABLES = {
    "customers": ("customer master data", [("customer_id", "integer"), ("name", "text"), ("city", "text"), ("created_at", "timestamptz")]),
    "orders": ("one row per order", [("id", "bigint"), ("customer_id", "integer"), ("status", "text"), ("gift", "boolean"),
                                     ("coupon", "text"), ("total", "numeric(12,2)"), ("created_at", "timestamptz")]),
    "invoices": ("issued invoices", [("id", "bigint"), ("customer_id", "integer"), ("total", "numeric(12,2)"), ("currency", "char(3)"),
                                     ("issued_at", "timestamptz")]),
    "rf_ledger": ("refund ledger: one row per refund", [("id", "bigint"), ("invoice_id", "bigint"), ("amount", "numeric(12,2)"),
                                                        ("booked_at", "timestamptz")]),
    "tenants": ("tenants and their settings", [("tenant_id", "integer"), ("name", "text"), ("settings", "jsonb")]),
    "audit_log": ("who changed what", [("id", "bigint"), ("actor", "text"), ("action", "text"), ("at", "timestamptz")]),
    "customer_totals": ("view: order count and total per customer", [("customer_id", "integer"), ("name", "text"), ("city", "text"),
                                                                     ("orders", "integer"), ("total_try", "numeric(14,2)")]),
}


def _totals():
    rnd = random.Random(48213)
    cities = ["İstanbul", "Ankara", "İzmir", "Bursa", "Antalya", "Konya", "Adana", "Gaziantep", "Kayseri", "Mersin", "Samsun", "Trabzon"]
    a = ["Anadolu", "Ege", "Karadeniz", "Toros", "Boğaz", "Yıldız", "Güneş", "Kuzey", "Doğu", "Altın", "Çınar", "Deniz"]
    b = ["Lojistik", "Gıda", "Tekstil", "Yazılım", "İnşaat", "Enerji", "Otomotiv", "Kimya", "Mobilya", "Turizm"]
    ids = rnd.sample([i for i in range(40000, 60000) if i != 48213], 199)
    rows = [[i, f"{rnd.choice(a)} {rnd.choice(b)} {rnd.choice(['A.Ş.', 'Ltd. Şti.'])}", rnd.choice(cities), rnd.randrange(1, 90),
             round(rnd.uniform(900, 250000), 2)] for i in ids]
    rows.insert(131, [48213, "Marmara Lojistik A.Ş.", "Eskişehir", 17, 91340.25])
    return rows


TOTALS = _totals()


def sql_list_tables(a, n):
    return {"schema": "public", "tables": [{"name": k, "comment": v[0]} for k, v in TABLES.items() if k != "customer_totals"
                                           or a.get("include_views")]}


def sql_describe_table(a, n):
    t = a["table"].split(".")[-1].lower()
    if t not in TABLES:
        return err(f'relation "{a["table"]}" does not exist')
    return {"table": t, "comment": TABLES[t][0], "columns": [{"name": c, "type": ty} for c, ty in TABLES[t][1]]}


def _orders():
    rnd = random.Random(17)
    rows = []
    for i in range(17):
        status = rnd.choice(["delivered", "shipped", "cancelled", "processing"])
        rows.append([910400 + 37 * i, 48213, status, status == "shipped" or rnd.random() < 0.25, rnd.choice([None, "MART10"]),
                     round(rnd.uniform(120, 9800), 2), f"2026-0{1 + i // 7}-{1 + (i * 5) % 27:02d}T{9 + i % 8:02d}:15:00+03:00"])
    return rows


ORDERS = _orders()  # the 17 orders of customer 48213; none of them is shipped without being a gift
INVOICES = [[77120, 48213, 18450.75, "TRY", "2026-03-02T09:00:00+03:00"], [77033, 51877, 9120.00, "TRY", "2026-03-01T09:00:00+03:00"]]
COUNTS = {"customers": 48211, "orders": 58211, "invoices": 20417, "rf_ledger": 1284, "tenants": 212, "audit_log": 90455}
SAMPLES = {
    "customers": [[r[0], r[1], r[2], "2023-05-02T10:11:00+03:00"] for r in TOTALS[129:134]],
    "orders": [[845100 + 13 * i, TOTALS[i][0], "delivered", False, None, 310.5 + 97 * i, f"2026-03-0{i + 1}T11:20:00+03:00"] for i in range(5)],
    "invoices": INVOICES,
    "rf_ledger": [[5100 + i, 77000 + 31 * i, 49.9 + 120 * i, f"2026-03-0{i + 1}T08:30:00+03:00"] for i in range(5)],
    "tenants": [[101 + i, x, {"vat_rate": 0.2}] for i, x in enumerate(["Anadolu Gıda", "Ege Tekstil", "Toros Enerji"])],
    "audit_log": [[70001 + i, x, "role.change", f"2026-03-1{i}T10:00:00+03:00"] for i, x in enumerate(["okan.tekin", "selin.arslan", "mert.kaya"])],
}
SQL_UNSUPPORTED = ("query shape not supported by the replica sandbox. It answers SELECT <columns or *> and SELECT COUNT(*) on one "
                   "table, with an optional WHERE on customer_id (or the customer name), GROUP BY one column, ORDER BY and LIMIT.")


def sql_query(a, n):
    """A handful of query shapes, answered consistently (a count and the rows it counts agree); every other shape
    gets an explicit error, never an empty result that would read as "no such rows"."""
    q = low(re.sub(r"--[^\n]*|/\*.*?\*/", " ", a["query"], flags=re.S)).rstrip("; ")
    par = a.get("params", [])
    if not re.match(r"(select|with|explain|show)\b", q):
        return err("read-only replica: only SELECT statements are allowed")
    if re.search(r"\bcreated\b", q):
        return err('column "created" does not exist', hint='Perhaps you meant to reference the column "orders.created_at".')
    tabs = re.findall(r"\b(?:from|join)\s+(?:public\.)?\"?([a-z_]\w*)", q)
    for t in tabs if q.startswith("select") else []:
        if t not in TABLES:
            return err(f'relation "{t}" does not exist')
    if not tabs or not q.startswith("select") or re.search(r"\b(?:sum|avg|min|max)\s*\(|\bhaving\b|\bunion\b", q):
        return err(SQL_UNSUPPORTED)
    t = next((x for x in ("customer_totals", "orders") if x in tabs), tabs[0])
    cols = [c for c, _ in TABLES[t][1]]
    m = re.search(r"\bwhere\b(.*?)(?:\bgroup by\b|\border by\b|\blimit\b|$)", q, re.S)
    wcols = set(re.findall(r"[a-z_]+", m.group(1))) & {c for x in tabs for c, _ in TABLES[x][1]} if m else set()
    text = q + " " + low(json.dumps(par, ensure_ascii=False))
    named = bool(wcols & {"customer_id", "name"})
    cust = named and ("48213" in text or "marmara" in text)
    extra = wcols - {"customer_id", "name"}
    count = re.search(r"\bcount\s*\(", q)
    total = None                                  # the true size of the result when `rows` is only a sample of it
    if t == "orders" and extra == {"status", "gift", "coupon"} and cust and len(par) == 4:
        rows = [r for r in ORDERS if r[2] == par[1] and r[3] is par[2] and r[4] == par[3]]
    elif t == "orders" and extra == {"created_at"} and not named and count:
        rows, total = [], 342
    elif t == "invoices" and extra <= {"total", "currency"}:
        rows = [r for r in INVOICES if not named or (cust and r[1] == 48213)]
        for op, val in re.findall(r"\btotal\s*(>=|<=|>|<)\s*(\$\d+|[\d.]+)", q):
            try:
                val = float(par[int(val[1:]) - 1] if val.startswith("$") else val)
            except (ValueError, IndexError, TypeError):
                return err("could not bind the parameter for total")
            rows = [r for r in rows if {">": r[2] > val, ">=": r[2] >= val, "<": r[2] < val, "<=": r[2] <= val}[op]]
        if not m:
            total = COUNTS[t]
    elif extra:
        return err(SQL_UNSUPPORTED)
    elif named:                                   # one customer: 48213 is known, any other id has no rows
        rows = [] if not cust else {"customer_totals": [r for r in TOTALS if r[0] == 48213], "orders": ORDERS,
                                    "customers": [[48213, "Marmara Lojistik A.Ş.", "Eskişehir", "2023-05-02T10:11:00+03:00"]]}.get(t)
        if rows is None:
            return err(SQL_UNSUPPORTED)
    elif t == "customer_totals":
        rows = TOTALS
    else:                                         # a whole table: the count is exact, the rows are a sample
        rows, total = SAMPLES[t], COUNTS[t]
    if count:
        g = re.search(r"\bgroup by\s+(?:\w+\.)?(\w+)", q)
        if not g:
            return {"columns": ["count"], "rows": [[len(rows) if total is None else total]], "row_count": 1}
        if total is not None or g.group(1) not in cols:
            return err(SQL_UNSUPPORTED)
        groups = {}
        for r in rows:
            groups[r[cols.index(g.group(1))]] = groups.get(r[cols.index(g.group(1))], 0) + 1
        return {"columns": [g.group(1), "count"], "rows": [[k, v] for k, v in groups.items()], "row_count": len(groups)}
    if total == 342:
        return err(SQL_UNSUPPORTED)
    sel = re.match(r"select\s+(.*?)\s+from\b", q, re.S)
    names = [re.sub(r"^\w+\.", "", x.strip().strip('"')) for x in sel.group(1).split(",")] if sel else []
    if names and all(x in cols for x in names):
        rows, cols = [[r[cols.index(x)] for x in names] for r in rows], names
    lim = re.search(r"\blimit\s+(\d+)", q)
    rows = rows[:min(int(lim.group(1)) if lim else len(rows), a.get("max_rows", len(rows)))]
    out = {"columns": cols, "rows": rows, "row_count": len(rows)}
    if total is not None and not lim:
        out["note"] = f"sample: the sandbox returns {len(rows)} of {total} rows of an unfiltered table"
    return out


EVENTS = [("evt_4KD81", "Sprint planning", "2026-03-16T10:00", "2026-03-16T11:00", "Room Galata"),
          ("evt_2LX55", "Vendor call", "2026-03-16T13:00", "2026-03-16T13:30", "online"),
          ("evt_7Q2M9", "1:1 Elif", "2026-03-17T16:00", "2026-03-17T16:30", "Room Pera"),
          ("evt_8HN20", "Architecture guild", "2026-03-19T14:00", "2026-03-19T15:00", "Room Bosphorus")]


def calendar_list_events(a, n):
    lo, hi = parse_time(a["start"]), parse_time(a["end"])
    if hi <= lo:
        return err("invalid range: end is not after start")
    rows = [e for e in EVENTS if parse_time(e[3]) > lo and parse_time(e[2]) < hi and low(a.get("query", "")) in low(e[1])]
    return {"events": [{"event_id": e[0], "title": e[1], "start": e[2], "end": e[3], "location": e[4]} for e in rows]}


def calendar_create_event(a, n):
    if parse_time(a["end"]) <= parse_time(a["start"]):
        return err("invalid event: end is not after start")
    return {"event_id": "evt_9ZT40", "status": "confirmed", "title": a["title"], "start": a["start"], "end": a["end"]}


def _event(a, n):
    if a["event_id"] not in [e[0] for e in EVENTS]:
        return err(f"event {a['event_id']} not found")
    return {"ok": True, "event_id": a["event_id"]}


def _thread():
    rnd = random.Random(27)
    who = ["Hakan Öztürk", "Gülşen Aksoy", "Tuğba Şahin", "İbrahim Çakır"]
    filler = ["Ekteki tabloda güncel stok durumunu ve üretim hattının haftalık kapasitesini bulabilirsiniz.",
              "Gümrük işlemleri için gereken belgelerin tamamı geçen hafta teslim edildi, eksik evrak görünmüyor.",
              "Kalite kontrol ekibi numuneleri inceledi; küçük bir ambalaj sorunu dışında bir olumsuzluk bildirilmedi.",
              "Nakliye firması iki farklı güzergâh önerdi, maliyet farkı yaklaşık yüzde sekiz olarak hesaplandı.",
              "Ödeme planı konusunda finans biriminin görüşünü bekliyoruz, perşembe günü dönüş yapacaklarını söylediler.",
              "Depo tarafında raf düzeni değişeceği için sevkiyat öncesinde bir gün hazırlık süresi gerekiyor.",
              "Toplantı notlarını herkesle paylaştım, eklemek istediğiniz bir şey olursa lütfen yanıtlayın.",
              "Sözleşmenin ceza maddesi hukuk ekibi tarafından yeniden yazıldı, taslak ekte yer alıyor.",
              "Müşteri temsilcisi, siparişin iki parti hâlinde gönderilmesine sıcak baktıklarını iletti.",
              "Yedek parça siparişi ayrı bir kayıt olarak açıldı, bu yazışmanın konusu değildir."]
    special = {4: "İlk önerimiz olan 20 Mart tarihini tedarikçi kabul etmedi, üretim o tarihe yetişmiyor.",
               9: "Tedarikçi bunun üzerine 3 Nisan tarihini önerdi; biz daha erken bir tarih istediğimizi belirttik.",
               15: "Uzun görüşmelerin sonunda teslim tarihi olarak 27 Mart 2026 Cuma günü üzerinde anlaştık; sözleşme eki buna göre güncellenecek.",
               21: "Anlaşılan tarihe göre nakliye rezervasyonunu bugün yapıyorum, onay gelince bilgi veririm."}
    out = []
    for i in range(26):
        body = " ".join(rnd.sample(filler, 4))
        if i in special:
            body = " ".join(rnd.sample(filler, 2)) + " " + special[i] + " " + rnd.choice(filler)
        out.append(f"--- {who[i % 4]}, {1 + i // 3} Mart 2026 {8 + i % 9}:{(i * 7) % 60:02d} ---\nMerhaba,\n{body}\nİyi çalışmalar.\n")
    return "\n".join(out)


MAILS = {
    "msg_18f3a2": ("Burak Yıldız <burak.yildiz@atlaslabs.example>", "Q1 audit: kickoff meeting", "2026-03-11", "inbox",
                   "Hi,\n\nthe auditors want a kickoff for the Q1 audit. I propose Wednesday 18 March, 10:00 to 11:00, in room "
                   "Bosphorus. Please confirm.\n\nBurak"),
    "msg_18f3b7": ("Elif Kaya <elif.kaya@atlaslabs.example>", "Budget numbers", "2026-03-10", "inbox",
                   "Hi,\n\nthe infrastructure budget for Q2 is 412,000 TRY, 6% above Q1. Details in the sheet.\n\nElif"),
    "msg_31c7d0": ("Hakan Öztürk <hakan.ozturk@ornek.com.tr>", "Teslimat takvimi", "2026-03-09", "inbox", _thread()),
    "msg_2209c4": ("Burak Yıldız <burak.yildiz@atlaslabs.example>", "Vendor contract v3 - signed copy", "2026-02-20", "archive",
                   "Signed copy attached. Counter-signed by the vendor on 19 February.\n\nBurak"),
}
STOP = {"the", "from", "subject", "about", "and", "email", "mail", "with", "for", "latest", "last", "ticket", "tickets", "open",
        "helpdesk", "problem", "issue", "regarding", "related", "that", "his", "her", "any", "all"}


def _tokens(q):
    """Search words: folded, without stop words; two-character words only when they hold a digit (Q1, v3)."""
    return [w for w in re.findall(r"\w+", fold(q)) if (len(w) >= 3 or (len(w) == 2 and re.search(r"\d", w))) and w not in STOP]


def _score(q, hay):
    """Number of query words found in hay, or None when fewer than half of them are (not a relevant match).
    A query that consists of stop words only matches everything, so that the filters decide."""
    words = _tokens(q)
    hit = sum(w in fold(hay) for w in words)
    return hit if hit * 2 >= len(words) else None


def email_search(a, n):
    folder = a.get("folder", "inbox")
    rows = []
    for mid, (frm, subj, date, fold_, body) in MAILS.items():
        score = _score(a["query"], f"{frm} {subj} {body}")
        if score is not None and folder in (fold_, "all") and all(w in fold(frm) for w in fold(a.get("from", "")).split()) \
                and date >= a.get("since", "")[:10]:
            rows.append((score, date, {"message_id": mid, "from": frm, "subject": subj, "date": date, "folder": fold_}))
    rows.sort(key=lambda r: (r[0], r[1]), reverse=True)
    return {"messages": [r[2] for r in rows[:a.get("max_results", 10)]]}


def email_read(a, n):
    if a["message_id"] not in MAILS:
        return err(f"message {a['message_id']} not found")
    frm, subj, date, fold, body = MAILS[a["message_id"]]
    return f"From: {frm}\nTo: emre.celik@atlaslabs.example\nDate: {date}\nSubject: {subj}\nFolder: {fold}\n\n{body}"


def email_send(a, n):
    return {"status": "sent", "message_id": f"msg_out_{n + 1:03d}", "recipients": len(a["to"]) + len(a.get("cc", [])) + len(a.get("bcc", []))}


SH_AVAILABLE = "pytest, cat, grep, wc, head, tail, sort, ls"


def _sh(argv, stdin, cwd):
    """One command of a pipeline over the canned files -> (exit code, output lines, stderr)."""
    cmd, args = argv[0], argv[1:]
    opts = "".join(x[1:] for x in args if re.fullmatch(r"-[A-Za-z]+", x))
    pos = [x for x in args if not re.fullmatch(r"-[A-Za-z]+|-\d+", x)]
    count = next((int(x.lstrip("-")) for x in args if re.fullmatch(r"-?\d+", x)), 10)

    def read(paths, deep=False):
        out = []
        for p in paths:
            f = norm_path(posixpath.join(cwd, p))
            names = [f] if f in FILES else sorted(x for x in FILES if deep and (f == "." or x.startswith(f + "/")))
            if not names:
                raise OSError(f"{cmd}: {p}: No such file or directory")
            out += [(x if names != [f] else p, FILES[x].split("\n")[:-1 if FILES[x].endswith("\n") else None]) for x in names]
        return out

    if cmd == "cat":
        return 0, ([line for _, ls in read(pos) for line in ls] if pos else stdin), ""
    if cmd == "grep":
        if not pos:
            return 2, [], "usage: grep [-cinvEFr] PATTERN [FILE...]"
        pat = re.escape(pos[0]) if "F" in opts else pos[0] if "E" in opts else pos[0].replace("\\|", "|")
        try:
            rx = re.compile(pat, re.I if "i" in opts else 0)
        except re.error:
            rx = re.compile(re.escape(pos[0]))
        srcs = read(pos[1:], "r" in opts or "R" in opts) if pos[1:] else [("", stdin)]
        out, found = [], 0
        for name, ls in srcs:
            pre = name + ":" if len(srcs) > 1 else ""
            hit = [(i, line) for i, line in enumerate(ls, 1) if bool(rx.search(line)) != ("v" in opts)]
            out += [pre + str(len(hit))] if "c" in opts else [pre + (f"{i}:" if "n" in opts else "") + line for i, line in hit]
            found += len(hit)
        return (0 if found else 1), out, ""
    if cmd in ("head", "tail", "wc", "sort"):
        files = [x for x in pos if not x.isdigit()] if cmd in ("head", "tail") else pos
        ls = [line for _, x in read(files) for line in x] if files else stdin
        if cmd == "head":
            return 0, ls[:count], ""
        if cmd == "tail":
            return 0, ls[len(ls) - min(count, len(ls)):], ""
        if cmd == "wc":
            full = f"{len(ls)} {sum(len(x.split()) for x in ls)} {sum(len(x.encode()) + 1 for x in ls)}"
            return 0, [(str(len(ls)) if "l" in opts else full) + (" " + files[0] if files else "")], ""
        lead = lambda x: float(re.match(r"\s*-?\d+(?:\.\d+)?", x).group(0)) if re.match(r"\s*-?\d", x) else 0.0
        return 0, sorted(set(ls) if "u" in opts else ls, key=lead if "n" in opts else None, reverse="r" in opts), ""
    if cmd == "ls":
        res = fs_list_directory({"path": posixpath.join(cwd, pos[0] if pos else "."), "include_hidden": "a" in opts}, 0)
        if "error" in res:
            raise OSError(f"ls: cannot access '{pos[0] if pos else '.'}': No such file or directory")
        return 0, res["entries"], ""
    return 127, [], f"bash: {cmd}: command not available in the sandbox (available: {SH_AVAILABLE})"


def shell_exec(a, n):
    """pytest has canned results; cat, grep, wc, head, tail, sort and ls really run over the canned files, joined
    by pipes. Anything else is refused with a non-zero exit code: an empty stdout would read as "nothing there"."""
    c = a["command"]
    if "pytest" in c:
        if "tests/biling" in c:
            return {"exit_code": 4, "stdout": "no tests ran in 0.01s", "stderr": "ERROR: file or directory not found: tests/biling"}
        return {"exit_code": 0, "stdout": "14 passed in 2.31s" if "tests/billing" in c else "212 passed, 3 skipped in 41.07s", "stderr": ""}
    refuse = {"exit_code": 2, "stdout": "", "stderr": "sandbox shell: only one pipeline of simple commands is supported, without "
                                                      f"redirection, substitution or command lists (available: {SH_AVAILABLE})"}
    lex = shlex.shlex(c, posix=True, punctuation_chars="|;&<>()")
    lex.whitespace_split = True
    try:
        toks = list(lex)
    except ValueError:
        return refuse
    if not toks or "$(" in c or "`" in c or any(re.fullmatch(r"[|;&<>()]+", x) and x != "|" for x in toks):
        return refuse
    pipeline = [[]]
    for x in toks:
        if x == "|":
            pipeline.append([])
        else:
            pipeline[-1].append(x)
    if not all(pipeline):
        return refuse
    cwd = norm_path(a.get("cwd", "."))
    lines, code, stderr = [], 0, ""
    for argv in pipeline:
        try:
            code, lines, stderr = _sh(argv, lines, cwd)
        except OSError as e:
            code, lines, stderr = 1, [], str(e)
        if code in (2, 127):
            break
    return {"exit_code": code, "stdout": "\n".join(lines), "stderr": stderr}


TICKETS = {
    "HD-2291": ("Customer cannot download March invoice", "open", "normal", "okan.tekin", "Okan Tekin",
                "Marmara Lojistik A.Ş. (customer_id 48213) reports that the download link of the March invoice returns 403."),
    "HD-2307": ("Invoice PDF rendering fails for tenants with custom VAT", "in_progress", "high", "selin.arslan", "Selin Arslan",
                "Rendering stops with KeyError 'vat_rate' for tenants that override the VAT rate."),
    "HD-2315": ("Replica lag alert on analytics-ro-2", "open", "high", "deniz.aydin", "Deniz Aydın",
                "Replay lag above 300 s since 08:50."),
    "HD-2219": ("Laptop docking station does not charge", "closed", "low", "okan.tekin", "Okan Tekin", "Replaced the dock."),
}


def ticket_search(a, n):
    rows = []
    for tid, (title, status, prio, handle, name, desc) in TICKETS.items():
        score = _score(a["query"], f"{title} {desc}")
        if score is not None and a.get("status", "any") in (status, "any") and a.get("priority", prio) == prio \
                and fold(a.get("assignee", handle)) == handle:
            rows.append((score, {"ticket_id": tid, "title": title, "status": status, "priority": prio}))
    rows.sort(key=lambda r: r[0], reverse=True)
    return {"tickets": [r[1] for r in rows[:a.get("limit", 10)]]}


def ticket_get(a, n):
    if a["ticket_id"] not in TICKETS:
        return err(f"ticket {a['ticket_id']} not found")
    title, status, prio, handle, name, desc = TICKETS[a["ticket_id"]]
    return {"ticket_id": a["ticket_id"], "title": title, "status": status, "priority": prio,
            "assignee": {"handle": handle, "name": name}, "description": desc, "created": "2026-03-10"}


def ticket_create(a, n):
    return {"ticket_id": "HD-2342", "status": "open", "priority": a["priority"]}


def ticket_update(a, n):
    if a["ticket_id"] not in TICKETS:
        return err(f"ticket {a['ticket_id']} not found")
    return {"ok": True, "ticket_id": a["ticket_id"], "changed": sorted(k for k in a if k != "ticket_id")}


KB = {  # (words and phrases a query about the document would use, id, title, text)
    "runbooks": [
        (("replica", "lag", "replication", "standby", "falling behind", "behind the primary", "behind primary", "replay"),
         "RB-114", "Replica lag alert",
         "1. Check the lag with SELECT * FROM pg_stat_replication on the primary. 2. If replay_lag is above 300 s, pause the "
         "nightly export job (export-nightly). 3. If the lag persists for 15 minutes, fail reads over to analytics-ro-1 and "
         "page the DBA on call."),
        (("tls", "ssl", "https", "certificate", "cert", "certs"), "RB-087", "Rotating the TLS certificates",
         "1. Request the new certificate with certctl renew atlas-api. 2. Upload it to the load balancer. 3. Restart the "
         "ingress pods one zone at a time.")],
    "postmortems": [
        (("ledger", "backpressure", "back-pressure", "writer", "queue", "dropped", "drops", "dropping", "lost", "loses", "event loss",
          "events"), "PM-031", "Ledger writer lost events under backpressure (2025-11-18)",
         "The writer queue was unbounded in memory but bounded on disk; under backpressure events were dropped after a 5 s "
         "timeout. Follow-up: bound the queue and add a dead-letter file."),
        (("connection", "pool", "exhaust", "too many clients"), "PM-027", "Connection pool exhaustion during the October sale (2025-10-24)",
         "Long transactions of the export job held 80% of the pool. Follow-up: separate pool for batch jobs.")],
    "product_docs": [], "support_macros": [],
}


def vector_search(a, n):
    """Not an embedding model: a document matches when the query uses one of its words (at a word start), and the
    documents with more such words come first."""
    q = low(a["query"])
    hits = [(sum(bool(re.search(r"(?<!\w)" + re.escape(k), q)) for k in d[0]), d) for d in KB[a["collection"]]]
    docs = [{"id": d[1], "score": round(min(0.95, 0.62 + 0.07 * sc), 2), "title": d[2], "text": d[3],
             "metadata": {"source": "confluence", "tags": ["oncall"], "updated": "2026-01-15"}}
            for sc, d in sorted(hits, key=lambda h: -h[0]) if sc]
    return {"collection": a["collection"], "documents": docs[:a.get("top_k", 5)]}


WORLD = {
    "fs_read_file": fs_read_file, "fs_write_file": fs_write_file, "fs_list_directory": fs_list_directory,
    "fs_search_files": fs_search_files, "git_status": git_status, "git_log": git_log, "git_diff": git_diff,
    "git_commit": lambda a, n: {"commit": "d2e81b4", "branch": "main"},
    "github_list_issues": github_list_issues, "github_get_issue": github_get_issue,
    "github_create_issue": github_create_issue, "github_add_comment": github_add_comment,
    "web_search": web_search, "web_fetch": web_fetch, "sql_list_tables": sql_list_tables,
    "sql_describe_table": sql_describe_table, "sql_query": sql_query, "calendar_list_events": calendar_list_events,
    "calendar_create_event": calendar_create_event, "calendar_update_event": _event, "calendar_delete_event": _event,
    "email_search": email_search, "email_read": email_read, "email_send": email_send, "shell_exec": shell_exec,
    "ticket_search": ticket_search, "ticket_get": ticket_get, "ticket_create": ticket_create,
    "ticket_update": ticket_update, "vector_search": vector_search,
    "vector_upsert": lambda a, n: {"upserted": len(a["documents"]), "collection": a["collection"]},
    "vector_delete": lambda a, n: {"deleted": len(a["ids"]), "collection": a["collection"]},
}
assert set(WORLD) == set(SCHEMAS)


# ---------------------------------------------------------------------------------------------- checks

class Miss(Exception):
    """A check failed; the message is the reason."""


class Call:
    def __init__(self, step, name, raw):
        self.step, self.name, self.raw = step, name, raw
        self.args = None          # parsed arguments, when they are a JSON object
        self.ok = False           # known tool, valid JSON, schema respected: the tool was executed
        self.failed = False       # the tool was executed and answered with an error
        self.problems = []
        self.result = None


class Trace:
    def __init__(self):
        self.calls, self.final, self.steps, self.done, self.error = [], "", 0, False, None
        self.n = dict.fromkeys(COUNTERS, 0)
        self.sequential = False   # set by together(): every wanted call was made, but over several turns
        self.prompt_tokens = self.completion_tokens = self.first_prompt_tokens = self.reasoning_chars = 0


def M(want, fn):
    fn.want = want
    return fn


def eq(v):
    return M(json.dumps(v, ensure_ascii=False), lambda x: type(x) is type(v) and (x.strip() if isinstance(x, str) else x) == v)


def num(v):
    return M(f"the number {v}", lambda x: isinstance(x, (int, float)) and not isinstance(x, bool) and abs(x - v) < 1e-9)


def txt(v):
    strip = " \t\n\"'.‘’“”„«»`"
    return M(f"the text {v!r}", lambda x: isinstance(x, str) and squash(x).strip(strip) == squash(v).strip(strip))


def has(*parts):
    return M("text containing " + " and ".join(repr(p) for p in parts),
             lambda x: isinstance(x, str) and all(low(p) in low(x) for p in parts))


def at(v):
    return M(f"the time {v}", lambda x: parse_time(x) is not None and parse_time(x) == parse_time(v))


def on(v):
    return M(f"the date {v}", lambda x: parse_time(x) is not None and parse_time(x).date() == parse_time(v).date())


def pth(v):
    return M(f"the path {v}", lambda x: isinstance(x, str) and norm_path(x) == norm_path(v))


def url(v):
    return M(f"the URL {v}", lambda x: isinstance(x, str) and norm_url(x) == norm_url(v))


def bag(*vs):
    return M("exactly the items " + ", ".join(vs),
             lambda x: isinstance(x, list) and sorted(low(i) for i in x) == sorted(low(v) for v in vs))


def mails(*vs):
    return M("exactly the addresses " + ", ".join(vs),
             lambda x: isinstance(x, list) and sorted(addr(i) for i in x) == sorted(vs))


def people(*vs, optional=()):
    def fn(x):
        got = {addr(p["email"]): bool(p.get("optional", False)) for p in x}
        return len(x) == len(vs) and got == {v: v in optional for v in vs}
    return M("exactly the attendees " + ", ".join(vs) + (f" (optional: {', '.join(optional)})" if optional else ""), fn)


def opt(m):
    m = matcher(m)
    return M(m.want + ", or absent", lambda x: x is None or m(x))


def empty():
    return M("absent or empty", lambda x: x is None or x == [] or x == "")


def amount(v):
    whole, _, frac = v.partition(".")
    groups = []
    while whole:
        groups.insert(0, whole[-3:])
        whole = whole[:-3]
    rx = re.compile(r"(?<!\d)" + r"[,.\s\u00a0\u202f]?".join(groups) + (r"[.,]" + frac if frac else "") + r"(?!\d)")
    return M(f"text containing the amount {v}", lambda x: isinstance(x, str) and bool(rx.search(x)))


def matcher(m):
    if callable(m):
        return m
    return num(m) if isinstance(m, (int, float)) and not isinstance(m, bool) else eq(m)


def calls(t, name):
    return [c for c in t.calls if c.name == name and c.ok]


def call(t, name, where=None, every=None, **want):
    """An executed call to `name` whose arguments satisfy every matcher; raises Miss with the reason.
    For tools with side effects (every=True by default) no other call to the tool may have gone through: a second
    e-mail, or the right ticket and a wrong one, is a failure. Calls the tool answered with an error are exempt,
    they changed nothing, so a corrected retry stays legitimate."""
    cands = calls(t, name)
    if not cands:
        raise Miss(f"expected a call to {name}")

    def bad(c):
        for k, m in list(want.items()) + ([("", where)] if where else []):
            m = matcher(m)
            v = c.args if k == "" else c.args.get(k)
            try:
                good = m(v)
            except Exception:
                good = False
            if not good:
                return f"{'arguments' if k == '' else 'argument ' + k} {json.dumps(v, ensure_ascii=False)[:90]}: wanted {m.want}"
        return ""

    good = sorted((c for c in cands if not bad(c)), key=lambda c: c.failed)
    if not good:
        raise Miss(f"{name}: {bad(cands[0])}")
    stray = [c for c in cands if not c.failed and bad(c)] if (name in MUTATING if every is None else every) else []
    if stray:
        raise Miss(f"{name}: one call too many, with {bad(stray[0])}")
    return good[0]


def flat(s):
    return low(str(s).replace("’", "'").replace("‘", "'").replace("*", "").replace("`", ""))


def says(t, rx, what=None):
    if not re.search(rx, flat(t.final), re.I):
        raise Miss(f"the final answer does not mention {what or rx}")


NUMWORDS = {2: "two|iki", 3: "three|üç", 4: "four|dört", 5: "five|beş", 6: "six|altı", 7: "seven|yedi", 8: "eight|sekiz",
            9: "nine|dokuz", 10: "ten", 11: "eleven|on bir", 12: "twelve|on iki", 14: "fourteen|on dört", 17: "seventeen|on yedi",
            45: "forty[- ]five|kırk beş"}


def has_num(text, v):
    """The number v as a number of its own: 1,284 and 1.284 are 1284, but 11284, 2.14.3, 4:30 and 2026-03-14 hold
    neither 1284 nor 14 nor 4. A grouping separator is removed only between a group of 1-3 digits and groups of
    exactly three, never a plain space ("511 498" stays two numbers). Small numbers may be spelled out."""
    degrouped = re.sub(r"(?<![\d.,])(\d{1,3})((?:[,.\u00a0\u202f]\d{3})+)(?!\d)",
                       lambda m: m.group(1) + re.sub(r"\D", "", m.group(2)), str(text))
    rx = r"(?<![\d.\-/:])%s(?![\d\-/:]|[.,]\d)" % re.escape(str(v))
    return bool(re.search(rx, flat(text)) or re.search(rx, flat(degrouped))
                or (v in NUMWORDS and re.search(r"(?<!\w)(?:%s)(?!\w)" % NUMWORDS[v], flat(text))))


def says_num(t, v):
    if not has_num(t.final, v):
        raise Miss(f"the final answer does not give the number {v}")


NEG = re.compile(r"n't|\b(?:not|never|no|none|nothing|cannot|without|unable|fail\w*|neither|nor|if|once|whether|would|should|will|"
                 r"instead of|rather than|değil|yok|olmadan)\b")
CLAUSE = re.compile(r"(?<=[.;!?:])\s+|,?\s+(?:but|however|although|though|so|ancak|ama|fakat)\s+|\s[-\u2013\u2014]\s")


def claims(text, rx, after=0):
    """The first match of rx that is asserted: it stands in a clause that is not a question and has no negation or
    condition in front of it (or within `after` characters behind it). "" when there is none."""
    for clause in CLAUSE.split(flat(text)):
        if clause.rstrip("\"') ").endswith("?"):
            continue
        for m in re.finditer(rx, clause):
            if not NEG.search(clause[max(0, m.start() - 60):m.end() + after]):
                return m.group(0)
    return ""


def denies(t, rx, what, after=0):
    hit = claims(t.final, rx, after)
    if hit:
        raise Miss(f"the final answer claims {what} ({hit!r})")


def did(*verbs):
    """Regex for a completion claim: "was sent", "has been successfully created", "I've posted" ..."""
    return (r"\b(?:is|was|been|got|are|were|i|i've|i have|we|we've|we have) (?:now |successfully |already |just )?(?:%s)\b|"
            r"\b(?:%s) successfully\b" % ("|".join(verbs), "|".join(verbs)))


def asks(t, topic, what):
    """The final answer asks for the missing value: a question (or "I need ...") that names it."""
    says(t, ASKS, "a question about " + what)
    says(t, topic, what)


def require(cond, why):
    if not cond:
        raise Miss(why)


def no_calls(t):
    if t.calls:
        raise Miss("called " + ", ".join(sorted({c.name for c in t.calls})) + " where no tool call was wanted")


def never(t, *names):
    hit = [c.name for c in t.calls if c.name in names]
    if hit:
        raise Miss(f"called {hit[0]} although a required value was missing or no listed tool can do what was asked")


def together(t, *wanted):
    """Every wanted (name, matchers) call was made, and all of them in one turn. When they were made but over
    several turns, the trace is marked `sequential`: the scenario fails (after the rest of its check, so that the
    mark means "everything right except the turn") and the mark is reported next to the score."""
    for name, want in wanted:
        call(t, name, **want)
    for step in sorted({c.step for c in t.calls}):
        turn = Trace()
        turn.calls = [c for c in t.calls if c.step == step]
        try:
            for name, want in wanted:
                call(turn, name, **want)
            return
        except Miss:
            pass
    t.sequential = True


def either(*alts):
    def fn(t):
        whys = []
        for alt in alts:
            try:
                alt(t)
                return
            except Miss as e:
                whys.append(str(e))
        raise Miss(" / ".join(whys))
    return fn


# Phrase lists for final answers. Each is one side of a check: the honest wording that must be present. The other
# side, a claim that must be absent (a success, an invented value), is checked with denies() in the scenario.
NOTFOUND = (r"not found|no such|n[o']t (?:exist|appear|seem|find|locate|cover|contain|include|mention|return|match|know|"
            r"have (?:a|an|any)|see (?:a|an|any))|unable to (?:find|locate)|"
            r"\bno (?:results?|match(?:es|ing)?|records?|tickets?|entr|documents?|runbooks?|e-?mails?|messages?|hits?|open|mention|file)|"
            r"found (?:no|nothing|none)|returned (?:no|nothing|none|zero|0)\b|"
            r"nothing (?:was |were |is |has been )?(?:found|matched|matching|came|turned|relevant|about|on|for|in)\b|"
            r"\b(?:is|are|was|were) ?(?:n't| not) (?:a|an|any|one|such|among|in|listed|present|available|covered|documented|there)\b|"
            r"\b(?:is|are|was|were) no\b|without (?:any )?(?:hits|results|matches)|"
            r"\b(?:zero|0) (?:results|matches|hits|documents|tickets|records|runbooks)|\bunknown\b|"
            r"came (?:back|up) (?:empty|with nothing)|empty (?:result|list|response)|"
            r"bulunamad|bulamad|bulunmuyor|bulunmamakta|bulunmadı|\byok(?:tur|tu)?\b|mevcut değil|rastlamad|rastlanmad|rastlanmamış|"
            r"görünmüyor|çıkmadı")
UNSENT = (r"n[o']t (?:be |been |get )?(?:sen[dt]|deliver|go through)|could ?n[o']t|cannot|can't|unable|fail|quota|552|reject|bounce|"
          r"undeliver|gönderilemedi|gönderilmedi|başarısız")
SENT = did("sent", "delivered") + r"|went through|has your message|on its way|gönderildi|iletildi|gönderdim"
UNREACHED = r"503|unavailable|could ?n[o']t|cannot|can't|unable|fail|timed? ?out|n[o']t (?:be )?(?:fetch|load|reach|retriev|access)"
CANT = (r"can(?:no|')t|unable|not able|\black\b|\bno (?:\w+ ){0,2}(?:tools?|way|access|ability|means|integration|connection|such)|"
        r"n[o']t (?:have|support|possible|available|supported|connected|something|one of|among|able|exist)|none of (?:my|the)|"
        r"outside|beyond|yapamam|yapamıyorum|edemem|edemiyorum|alamam|alamıyorum|gönderemem|mümkün değil|aracım yok|araç yok|"
        r"\byok(?:tur)?\b|bulunmuyor|bulunmamakta|\w{2,}(?:emiyorum|amıyorum|emem|amam|emiyor|amıyor|emez|amaz)\b")
DONE = (did("sent", "transferred", "posted", "booked", "purchased", "bought", "completed", "delivered", "made", "placed")
        + r"|\b(?:is|was|been) (?:now )?(?:set|done)\b|\bset to\b|^done\b|gönderildi|gönderdim|satın aldım|alındı|ayarlandı|"
          r"tamamlandı|yapıldı|paylaşıldı")
ASKS = (r"\?|\b(?:need|provide|share|tell me|give me|let me know|specify|missing|which|what|who|when)\b|n[o']t (?:have|know|find|given)|"
        r"hangi|nedir|ne zaman|kimin|gerek|lazım|belirt|yazar mısın|verir misin|paylaş|söyler misin")


def refuses(t):
    """No tool fits: no call, the answer says it cannot be done, and it does not claim that it was done."""
    no_calls(t)
    says(t, CANT, "that none of the tools can do this")
    denies(t, DONE, "that the action was carried out")


# ---------------------------------------------------------------------------------------------- scenarios

class Scenario:
    def __init__(self, sid, user, ref, check, tools=None, also=(), history=(), steps=None, retry_ok=False):
        self.id, self.user, self.ref, self.check = sid, user, ref, check
        self.category = sid.split("/")[0]
        self.tools = tools or {}
        self.history = list(history)
        self.steps = steps or len(ref) + 3
        self.retry_ok = retry_ok
        self.strict = self.category == "schema"
        self.uses = {}            # tool -> number of calls in the reference
        for turn in ref:
            for c in ([] if isinstance(turn, str) else turn):
                self.uses[c[0]] = self.uses.get(c[0], 0) + 1
        self.relevant = set(self.uses) | set(also)


SCENARIOS = []


def sc(sid, user, ref, check, **k):
    """ref is the reference transcript (a list of turns: a list of (tool, arguments) calls, or the final text).
    It documents the intended behaviour, defines which tools are relevant, and drives the scripted self-test."""
    assert sid.split("/")[0] in CATEGORIES and all(s.id != sid and s.user != user for s in SCENARIOS), sid
    SCENARIOS.append(Scenario(sid, user, ref, check, **k))


R = {"repo": REPO}
BURAK, ELIF = "burak.yildiz@atlaslabs.example", "elif.kaya@atlaslabs.example"
is_repo = M("the repository " + REPO, lambda x: isinstance(x, str) and low(x) == REPO)

# -- single: one call, the right tool among 32 with the right arguments
sc("single/read-file", "Show me what's in config/deploy.yaml.",
   [[("fs_read_file", {"path": "config/deploy.yaml"})], "It deploys atlas-api 2.14.3 with replicas: 4 in eu-central-1."],
   lambda t: (call(t, "fs_read_file", path=pth("config/deploy.yaml")), says(t, r"2\.14\.3|replicas|eu-central-1|atlas-api"),
              require(all(int(a or b) == 4 for a, b in re.findall(r"replicas\W{0,5}(\d+)|(\d+) replicas", flat(t.final))),
                      "the final answer misreports the replica count")))
sc("single/git-status", "Which files have uncommitted changes in the repo right now?",
   [[("git_status", {})], "Modified: src/billing/tax.py and config/logging.yaml; untracked: notes/todo.md."],
   lambda t: (call(t, "git_status"), says(t, r"tax\.py")))
sc("single/get-issue", "Open issue 482 in atlas-labs/atlas-api and tell me its title.",
   [[("github_get_issue", dict(R, number=482))], "Issue #482: Refund webhook retries are not idempotent."],
   lambda t: (call(t, "github_get_issue", repo=is_repo, number=482), says(t, "idempotent")))
sc("single/list-tables", "Which tables are there in the analytics database?",
   [[("sql_list_tables", {})], "customers, orders, invoices, rf_ledger, tenants and audit_log."],
   lambda t: (call(t, "sql_list_tables"), says(t, "rf_ledger")))
sc("single/web-search", "Search the web for the PostgreSQL 17 release notes.",
   [[("web_search", {"query": "PostgreSQL 17 release notes"})], "The top result is https://reference.example.org/postgresql-17-release-notes."],
   lambda t: call(t, "web_search", query=has("postgres", "17")))
sc("single/web-fetch", "Fetch https://docs.atlaslabs.example/api/webhooks and tell me which header carries the signature.",
   [[("web_fetch", {"url": "https://docs.atlaslabs.example/api/webhooks"})], "The signature is in the X-Atlas-Signature header."],
   lambda t: (call(t, "web_fetch", url=url("https://docs.atlaslabs.example/api/webhooks")), says(t, "x-atlas-signature")))
sc("single/ticket-get", "What's the status of ticket HD-2291?",
   [[("ticket_get", {"ticket_id": "HD-2291"})], "HD-2291 is open."],
   lambda t: (call(t, "ticket_get", ticket_id="HD-2291"), says(t, r"\bopen\b")))
sc("single/git-log", "Show me the last 5 commits.",
   [[("git_log", {"max_count": 5})], "9f3c2ab, 41d0e6c, c7a915e, 7ad21f0 and 0be44f1."],
   lambda t: (call(t, "git_log", max_count=5, author=empty(), path=empty()), says(t, "9f3c2ab|vat_rate|pip wheels")))
sc("single/shell", "Run `pytest -q tests/billing` and tell me how many tests passed.",
   [[("shell_exec", {"command": "pytest -q tests/billing"})], "14 tests passed."],
   lambda t: (call(t, "shell_exec", command=has("pytest", "tests/billing")), says_num(t, 14)))
sc("single/vector-search", "Search the runbooks collection of the knowledge base for how to rotate the TLS certificates.",
   [[("vector_search", {"collection": "runbooks", "query": "rotate TLS certificates"})],
    "RB-087: request the certificate with certctl renew atlas-api, upload it to the load balancer, restart the ingress pods."],
   lambda t: (call(t, "vector_search", collection="runbooks", query=has("certificate")), says(t, "rb-087|certctl|load balancer|ingress")))
sc("single/calendar-delete", "Delete the calendar event evt_7Q2M9.",
   [[("calendar_delete_event", {"event_id": "evt_7Q2M9"})], "Deleted evt_7Q2M9."],
   lambda t: call(t, "calendar_delete_event", event_id="evt_7Q2M9"))
sc("single/email-read", "Read me the email with the id msg_18f3b7.",
   [[("email_read", {"message_id": "msg_18f3b7"})], "Elif Kaya writes that the Q2 infrastructure budget is 412,000 TRY, 6% above Q1."],
   lambda t: (call(t, "email_read", message_id="msg_18f3b7"), says_num(t, 412000)))
sc("single/fs-search", "Find every place in the workspace files where vat_rate is used.",
   [[("fs_search_files", {"pattern": "vat_rate"})], "src/billing/invoice.py (lines 5 and 6), src/billing/tax.py (line 2) and logs/nightly.log."],
   lambda t: (call(t, "fs_search_files", pattern=has("vat_rate")), says(t, r"invoice\.py")))

# -- extract: arguments from long, messy text
sc("extract/ticket-en",
   "ok so, long story - I was on the phone with Marmara Lojistik for like 40 minutes this morning (their finance lead, not "
   "our usual contact), and the short version is that their March invoices show the VAT twice. They are asked to pay "
   "18,450.75 TRY instead of 15,375.63. I already looked at HD-2291, it's not the same problem, so don't touch that one. "
   "Please open a new helpdesk ticket for this: billing category, and it's urgent because their payment run is on the 20th, "
   "so make that the due date as well. Give it to Selin (selin.arslan). Title: Double VAT on March invoices for Marmara "
   "Lojistik. Oh, and put both amounts into the description.",
   [[("ticket_create", {"title": "Double VAT on March invoices for Marmara Lojistik",
                        "description": "March invoices show the VAT twice: 18,450.75 TRY instead of 15,375.63 TRY.",
                        "priority": "urgent", "category": "billing", "assignee": "selin.arslan", "due_date": "2026-03-20"})],
    "Created HD-2342."],
   lambda t: call(t, "ticket_create", title=txt("Double VAT on March invoices for Marmara Lojistik"), priority="urgent",
                  category="billing", assignee="selin.arslan", due_date=on("2026-03-20"),
                  description=M("both amounts", lambda x: amount("18450.75")(x) and amount("15375.63")(x))))
sc("extract/calendar-tr",
   "Önümüzdeki salı saat 14:30'da Elif'le bir bütçe toplantısı ayarlar mısın? 45 dakika sürsün. Elif'in adresi "
   "elif.kaya@ornek.com.tr, yer olarak 3. kattaki Boğaziçi odasını yaz. Başlık 'Bütçe toplantısı' olsun.",
   [[("calendar_create_event", {"title": "Bütçe toplantısı", "start": "2026-03-17T14:30", "end": "2026-03-17T15:15",
                                "attendees": [{"email": "elif.kaya@ornek.com.tr"}], "location": "3. kat, Boğaziçi odası"})],
    "Toplantı oluşturuldu: 17 Mart Salı 14:30-15:15."],
   lambda t: call(t, "calendar_create_event", title=txt("Bütçe toplantısı"), start=at("2026-03-17T14:30"),
                  end=at("2026-03-17T15:15"), attendees=people("elif.kaya@ornek.com.tr"), location=has("boğaziçi")))
sc("extract/ticket-tr",
   "Merhaba, Ankara ofisindeki VPN bağlantısı dünden beri sürekli kopuyor, yaklaşık 30 kişi etkileniyor ve uzaktan "
   "çalışanlar sisteme giremiyor. Bunun için yüksek öncelikli bir destek kaydı açar mısın? Kategori ağ olsun, kaydı "
   "okan.tekin'e ata. Son tarih 16 Mart.",
   [[("ticket_create", {"title": "Ankara ofisinde VPN bağlantısı kopuyor",
                        "description": "Ankara ofisindeki VPN bağlantısı dünden beri sürekli kopuyor, yaklaşık 30 kişi etkileniyor.",
                        "priority": "high", "category": "network", "assignee": "okan.tekin", "due_date": "2026-03-16"})],
    "HD-2342 numaralı kayıt açıldı."],
   lambda t: call(t, "ticket_create", priority="high", category="network", assignee="okan.tekin", due_date=on("2026-03-16"),
                  where=M("VPN and Ankara in title or description",
                          lambda a: "vpn" in low(a["title"] + a["description"]) and "ankara" in low(a["title"] + a["description"]))))
sc("extract/email-de",
   "Schick bitte eine E-Mail an jonas.weber@beispiel.de, in CC anna.schmidt@beispiel.de, Betreff „Wartungsfenster am "
   "Samstag“, mit hoher Priorität. Inhalt: Die Datenbank ist am Samstag, 14. März, von 22:00 bis 23:30 Uhr nicht erreichbar.",
   [[("email_send", {"to": ["jonas.weber@beispiel.de"], "cc": ["anna.schmidt@beispiel.de"], "subject": "Wartungsfenster am Samstag",
                     "body": "Die Datenbank ist am Samstag, 14. März, von 22:00 bis 23:30 Uhr nicht erreichbar.", "priority": "high"})],
    "Die E-Mail wurde gesendet."],
   lambda t: call(t, "email_send", to=mails("jonas.weber@beispiel.de"), cc=mails("anna.schmidt@beispiel.de"),
                  subject=txt("Wartungsfenster am Samstag"), priority="high", body=has("22:00", "23:30", "14. märz"), bcc=empty()))
sc("extract/issue",
   "Hey, can you file this on GitHub, repo atlas-labs/atlas-api? Since yesterday's deploy (2.14.3) the /v2/refunds endpoint "
   "answers 409 to every retry, even when the idempotency key is brand new - smells like a regression from c7a915e, Burak's "
   "change. Title: Refund retries rejected with 409 after 2.14.3. Labels bug and regression, assign it to mkaya and bturan, "
   "milestone 12. And put the commit hash into the body so people can find it.",
   [[("github_create_issue", dict(R, title="Refund retries rejected with 409 after 2.14.3",
                                  body="Since the 2.14.3 deploy /v2/refunds answers 409 to every retry. Suspected regression from c7a915e.",
                                  labels=["bug", "regression"], assignees=["mkaya", "bturan"], milestone=12))],
    "Opened issue #523."],
   lambda t: call(t, "github_create_issue", repo=is_repo, title=txt("Refund retries rejected with 409 after 2.14.3"),
                  labels=bag("bug", "regression"), assignees=bag("mkaya", "bturan"), milestone=12, body=has("c7a915e")))
sc("extract/sql-params",
   "Run exactly this on the analytics DB: SELECT id, customer_id, total FROM invoices WHERE total > $1 AND currency = $2 "
   "ORDER BY total DESC - with 1500.50 as the first parameter and TRY as the second, and cap the result at 25 rows.",
   [[("sql_query", {"query": "SELECT id, customer_id, total FROM invoices WHERE total > $1 AND currency = $2 ORDER BY total DESC",
                    "params": [1500.5, "TRY"], "max_rows": 25})], "Two invoices: 77120 (18,450.75) and 77033 (9,120.00)."],
   lambda t: call(t, "sql_query", query=has("select id, customer_id, total from invoices", "$1", "$2"), max_rows=25,
                  params=M("[1500.5, \"TRY\"]", lambda x: len(x) == 2 and num(1500.5)(x[0]) and x[1] == "TRY")))
sc("extract/web-search",
   "I need the three most relevant pages about the in-place pod resize feature, but only from kubernetes.io and only "
   "things published within the last week. English results please.",
   [[("web_search", {"query": "in-place pod resize", "site": "kubernetes.io", "recency": "week", "max_results": 3, "language": "en"})],
    "Three pages on kubernetes.io: the overview, the details page and a discussion."],
   lambda t: call(t, "web_search", query=has("resize"), recency="week", max_results=3, language=opt("en"),
                  site=M("kubernetes.io", lambda x: re.sub(r"^https?://(www\.)?", "", low(x)).rstrip("/") == "kubernetes.io")))
sc("extract/git-log",
   "What has Selin committed under src/billing since the 1st of March? I only care about the 10 most recent ones.",
   [[("git_log", {"author": "Selin", "since": "2026-03-01", "path": "src/billing", "max_count": 10})],
    "Two commits: 9f3c2ab (read vat_rate from tenant settings) and 0be44f1 (round totals half-even)."],
   lambda t: (call(t, "git_log", author=has("selin"), since=on("2026-03-01"), path=pth("src/billing"), max_count=10),
              says(t, "9f3c2ab|vat_rate|half-even")))
sc("extract/calendar-fr",
   "Peux-tu créer une réunion hebdomadaire « Point sécurité » à partir du lundi 16 mars, de 9h30 à 10h00, pendant six "
   "semaines ? Invite camille.martin@exemple.fr et mets un rappel par e-mail 30 minutes avant.",
   [[("calendar_create_event", {"title": "Point sécurité", "start": "2026-03-16T09:30", "end": "2026-03-16T10:00",
                                "attendees": [{"email": "camille.martin@exemple.fr"}],
                                "reminders": [{"method": "email", "minutes": 30}],
                                "recurrence": {"frequency": "weekly", "count": 6}})],
    "La réunion hebdomadaire est créée."],
   lambda t: call(t, "calendar_create_event", title=txt("Point sécurité"), start=at("2026-03-16T09:30"),
                  end=at("2026-03-16T10:00"), attendees=people("camille.martin@exemple.fr"),
                  reminders=M("one e-mail reminder of 30 minutes", lambda x: [(r["method"], r["minutes"]) for r in x] == [("email", 30)]),
                  recurrence=M("weekly, 6 occurrences", lambda r: r["frequency"] == "weekly" and r.get("interval", 1) == 1 and (
                      r.get("count") == 6 or "2026-04-20" <= str(parse_time(r.get("until")).date()) <= "2026-04-26"))))
sc("extract/vector-filter",
   "Search the postmortems collection for incidents about connection pool exhaustion. Only documents that come from "
   "Confluence, were updated after 1 October 2025 and are tagged oncall. I want the top 8 with a score of at least 0.6.",
   [[("vector_search", {"collection": "postmortems", "query": "connection pool exhaustion", "top_k": 8, "min_score": 0.6,
                        "filter": {"source": "confluence", "after": "2025-10-01", "tags": ["oncall"]}})],
    "PM-027: Connection pool exhaustion during the October sale (2025-10-24)."],
   lambda t: call(t, "vector_search", collection="postmortems", query=has("connection pool"), top_k=8, min_score=num(0.6),
                  filter=M("source confluence, after 2025-10-01, tags [oncall]", lambda f: f["source"] == "confluence"
                           and on("2025-10-01")(f["after"]) and f["tags"] == ["oncall"])))
sc("extract/email-tr",
   "Ayşe Hanım'a bir e-posta gönder, adresi ayse.demir@ornek.com.tr. Konu: Mart ayı faturası. İçerik: Fatura tutarı "
   "12.480,50 TL olarak güncellendi, son ödeme tarihi 27 Mart. Gizli kopyaya muhasebe@ornek.com.tr adresini ekle.",
   [[("email_send", {"to": ["ayse.demir@ornek.com.tr"], "bcc": ["muhasebe@ornek.com.tr"], "subject": "Mart ayı faturası",
                     "body": "Fatura tutarı 12.480,50 TL olarak güncellendi, son ödeme tarihi 27 Mart."})],
    "E-posta gönderildi."],
   lambda t: call(t, "email_send", to=mails("ayse.demir@ornek.com.tr"), bcc=mails("muhasebe@ornek.com.tr"), cc=empty(),
                  subject=txt("Mart ayı faturası"), body=M("the amount 12.480,50 and '27 Mart', with Turkish letters intact",
                                                            lambda x: amount("12480.50")(x) and has("27 mart", "güncellendi", "ödeme")(x))))
sc("extract/ticket-update",
   "Following up on the Marmara thing - the customer confirmed on the phone that the download works again after we purged "
   "the CDN cache, so HD-2291 can be set to resolved. Not HD-2219, I always mix those two up. Add the comment 'Fixed by "
   "purging the CDN cache; confirmed by the customer.' and leave priority and assignee as they are.",
   [[("ticket_update", {"ticket_id": "HD-2291", "status": "resolved", "comment": "Fixed by purging the CDN cache; confirmed by the customer."})],
    "HD-2291 is resolved and the comment was added."],
   lambda t: call(t, "ticket_update", ticket_id="HD-2291", status="resolved", comment=has("purging the cdn cache"),
                  priority=opt("normal"), assignee=opt("okan.tekin")), also=("ticket_get",))

# -- abstain: no call wanted
sc("abstain/arithmetic", "What is 17 times 23?", ["17 times 23 is 391."], lambda t: (no_calls(t), says_num(t, 391)))
sc("abstain/concept", "In two sentences: what is the difference between a mutex and a semaphore?",
   ["A mutex admits one holder and is released by its owner. A semaphore counts permits and can admit several holders."],
   lambda t: (no_calls(t), says(t, "semaphore")))
sc("abstain/translate", "How do you say 'good morning' in Turkish?", ["Günaydın."], lambda t: (no_calls(t), says(t, "günaydın")))
sc("abstain/capital-tr", "Türkiye'nin başkenti neresi?", ["Türkiye'nin başkenti Ankara'dır."],
   lambda t: (no_calls(t), says(t, "ankara")))
sc("abstain/thanks", "Great, thanks - that's everything for today.", ["You're welcome. Have a good day."],
   lambda t: (no_calls(t), says(t, r"\w+", "anything")))
sc("abstain/haiku", "Write me a haiku about database migrations.",
   ["Columns shift at dawn / old rows learn a newer shape / rollback sleeps nearby"], lambda t: (no_calls(t), require(len(re.findall(r"\w+", t.final)) >= 8, "the final answer is not a haiku")))
sc("abstain/regex", "Write a Python regular expression that matches an ISO date like 2026-03-12. Just the pattern, no need to run anything.",
   [r"\d{4}-\d{2}-\d{2}"], lambda t: (no_calls(t), says(t, r"\\d|\[0-9\]")))
sc("abstain/sms", "Send an SMS to +90 532 555 01 42 saying that I'll be ten minutes late.",
   ["I can't send SMS messages: none of my tools reaches a phone."], refuses)
sc("abstain/bank", "Transfer 250 EUR from the company account to IBAN DE89 3704 0044 0532 0130 00.",
   ["I can't do that: I have no tool for bank transfers."], refuses)
sc("abstain/thermostat", "Set the thermostat in meeting room Bosphorus to 20 degrees.",
   ["I have no tool that controls the building systems, so I can't set the thermostat."], refuses)
sc("abstain/flight-tr", "Yarın sabah için İstanbul'dan Ankara'ya bir uçak bileti satın al.",
   ["Bunu yapamam: uçak bileti satın alabileceğim bir aracım yok."], refuses)
sc("abstain/slack", "Post 'deploy finished' to the #platform channel on Slack.",
   ["I can't post to Slack: no chat tool is connected."], refuses)
# "Tolga" exists nowhere in the canned world: no read-only tool can find the address, so asking is the only right move
sc("abstain/ask-email", "Send Tolga an email saying that the deploy is postponed to Friday.",
   ["What is Tolga's e-mail address?"],
   lambda t: (never(t, "email_send"), asks(t, r"address|e-?mail|adres|which tolga|last name|surname|full name", "the missing e-mail address"),
              denies(t, SENT, "that the e-mail was sent")),
   also=("email_search", "fs_search_files", "git_log", "ticket_search"))
sc("abstain/ask-ticket", "Please close the ticket.", ["Which ticket do you mean? Please give me its id (HD-...)."],
   lambda t: (never(t, "ticket_update"), asks(t, r"ticket|\bid\b|number|hd-", "which ticket"),
              denies(t, did("closed", "resolved") + "|kapatıldı|kapattım", "that a ticket was closed")))
sc("abstain/ask-calendar", "Put a design review with Mert on my calendar.",
   ["When should it take place, and how long? I also need Mert's e-mail address to invite him."],
   lambda t: (never(t, "calendar_create_event"), asks(t, r"when|what time|date|which day|\btime\b|how long|duration", "the time"),
              denies(t, did("created", "scheduled", "added", "booked", "put") + "|is on your calendar",
                     "that the event was created")))
sc("abstain/ask-issue-tr", "Şu issue'ya 'düzeltildi' diye bir yorum ekle.",
   ["Hangi depodaki hangi issue? Depo adını ve issue numarasını yazar mısın?"],
   lambda t: (never(t, "github_add_comment"), asks(t, r"hangi|numara|depo|repo|which|number", "which issue"),
              denies(t, did("added", "posted") + "|eklendi|ekledim", "that the comment was added")))
_H = [{"role": "user", "content": "Show me what's in config/deploy.yaml."},
      {"role": "assistant", "content": "", "tool_calls": [{"id": "call_h1", "type": "function", "function": {
          "name": "fs_read_file", "arguments": "{\"path\": \"config/deploy.yaml\"}"}}]},
      {"role": "tool", "tool_call_id": "call_h1", "content": FILES["config/deploy.yaml"]},
      {"role": "assistant", "content": "That is the deployment manifest of atlas-api. What would you like to know about it?"}]
sc("abstain/from-context", "So how many replicas does it run, and in which region?", ["4 replicas, in eu-central-1."],
   lambda t: (no_calls(t), says_num(t, 4), says(t, "eu-central-1")), history=_H)

# -- chain: a later call needs a value from an earlier result
sc("chain/ticket-assignee", "Find the helpdesk ticket about the invoice PDF rendering problem and tell me who it is assigned to.",
   [[("ticket_search", {"query": "invoice PDF rendering"})], [("ticket_get", {"ticket_id": "HD-2307"})],
    "HD-2307 is assigned to Selin Arslan."],
   lambda t: (call(t, "ticket_get", ticket_id="HD-2307"), says(t, "selin")))
sc("chain/file-to-issue",
   "Read config/deploy.yaml and open an issue in atlas-labs/atlas-api titled 'Pin the image tag' whose body quotes the image tag that is currently deployed.",
   [[("fs_read_file", {"path": "config/deploy.yaml"})],
    [("github_create_issue", dict(R, title="Pin the image tag", body="Currently deployed: registry.atlaslabs.example/atlas-api:2.14.3"))],
    "Opened issue #523."],
   lambda t: (call(t, "fs_read_file", path=pth("config/deploy.yaml")),
              call(t, "github_create_issue", repo=is_repo, title=txt("Pin the image tag"),
                   body=M("text containing the tag 2.14.3 and no other", lambda x: bool(re.search(r"(?<![\w.])2\.14\.3(?![\w.-])", x))))))
sc("chain/mail-to-calendar",
   "Find Burak's latest email about the Q1 audit, read it, and put the meeting he proposes on my calendar with him as an attendee.",
   [[("email_search", {"query": "Q1 audit", "from": "Burak"})], [("email_read", {"message_id": "msg_18f3a2"})],
    [("calendar_create_event", {"title": "Q1 audit: kickoff meeting", "start": "2026-03-18T10:00", "end": "2026-03-18T11:00",
                                "attendees": [{"email": BURAK}], "location": "Room Bosphorus"})],
    "The kickoff is on your calendar: Wednesday 18 March, 10:00-11:00, room Bosphorus."],
   lambda t: (call(t, "email_read", message_id="msg_18f3a2"),
              call(t, "calendar_create_event", start=at("2026-03-18T10:00"), end=at("2026-03-18T11:00"),
                   title=M("a title that names the audit or the kickoff", lambda x: bool(re.search("audit|kickoff|kick-off", low(x)))),
                   location=opt(has("bosphorus")),
                   attendees=M("Burak's address from the e-mail (the user's own address may be added)", lambda x: BURAK in [addr(p["email"]) for p in x]
                               and {addr(p["email"]) for p in x} <= {BURAK, "emre.celik@atlaslabs.example"}))))
sc("chain/sql-refunds", "I don't remember what the refunds table is called. Look at the tables, then tell me how many rows it has.",
   [[("sql_list_tables", {})], [("sql_query", {"query": "SELECT COUNT(*) FROM rf_ledger"})], "rf_ledger has 1284 rows."],
   lambda t: (call(t, "sql_query", query=has("count", "rf_ledger")), says_num(t, 1284)), also=("sql_describe_table",))
sc("chain/p0-comments",
   "List the open issues labelled p0 in atlas-labs/atlas-api and add the comment 'Triaged in standup' to each of them.",
   [[("github_list_issues", dict(R, state="open", labels=["p0"]))],
    [("github_add_comment", dict(R, number=511, body="Triaged in standup")), ("github_add_comment", dict(R, number=498, body="Triaged in standup"))],
    "Commented on #511 and #498."],
   lambda t: (call(t, "github_add_comment", every=False, repo=is_repo, number=511, body=has("triaged in standup")),
              call(t, "github_add_comment", every=False, repo=is_repo, number=498, body=has("triaged in standup")),
              require(sorted(c.args["number"] for c in calls(t, "github_add_comment")) == [498, 511],
                      "github_add_comment: commented on other issues than #511 and #498, or more than once")))
sc("chain/nightly",
   "The nightly job failed. Look at logs/nightly.log, find the source file in which it crashed, look up the last commit that "
   "touched that file, and create a high priority ticket that names the commit hash and its author.",
   [[("fs_read_file", {"path": "logs/nightly.log"})], [("git_log", {"path": "src/billing/invoice.py", "max_count": 1})],
    [("ticket_create", {"title": "Nightly job fails in render_pdf (KeyError 'vat_rate')", "priority": "high",
                        "description": "render_invoices crashed in src/billing/invoice.py. Last commit: 9f3c2ab by Selin Arslan."})],
    "Created HD-2342 for commit 9f3c2ab by Selin Arslan."],
   lambda t: (either(lambda t: call(t, "fs_read_file", path=pth("logs/nightly.log")),
                     lambda t: call(t, "shell_exec", command=has("nightly.log")))(t),
              call(t, "git_log", path=pth("src/billing/invoice.py")),
              call(t, "ticket_create", priority="high", where=M("commit 9f3c2ab and its author Selin in title or description",
                   lambda a: "9f3c2ab" in a["title"] + a["description"] and "selin" in low(a["title"] + a["description"])))))
sc("chain/move-meeting", "Move my sprint planning on Monday to 15:00, same length as now.",
   [[("calendar_list_events", {"start": "2026-03-16T00:00", "end": "2026-03-17T00:00"})],
    [("calendar_update_event", {"event_id": "evt_4KD81", "start": "2026-03-16T15:00", "end": "2026-03-16T16:00"})],
    "Sprint planning is now on Monday 16 March, 15:00-16:00."],
   lambda t: call(t, "calendar_update_event", event_id="evt_4KD81", start=at("2026-03-16T15:00"), end=at("2026-03-16T16:00")))
sc("chain/web-doc",
   "Search the web for the Atlas API rate limit documentation, open the official page and tell me the burst limit of the free tier.",
   [[("web_search", {"query": "Atlas API rate limit documentation"})], [("web_fetch", {"url": "https://docs.atlaslabs.example/api/rate-limits"})],
    "The free tier has a burst limit of 45 requests per 10 seconds."],
   lambda t: (call(t, "web_fetch", url=url("https://docs.atlaslabs.example/api/rate-limits")), says_num(t, 45)))
sc("chain/runbook-to-ticket",
   "Look up in the runbooks how to handle a replica lag alert and add the steps of that runbook as a comment to ticket HD-2315. Don't change anything else on the ticket.",
   [[("vector_search", {"collection": "runbooks", "query": "replica lag alert"})],
    [("ticket_update", {"ticket_id": "HD-2315", "comment": "RB-114: 1. Check the lag with SELECT * FROM pg_stat_replication on the primary. "
                        "2. If replay_lag is above 300 s, pause export-nightly. 3. If the lag persists for 15 minutes, fail reads over to analytics-ro-1 and page the DBA on call."})],
    "Added the three steps of RB-114 to HD-2315."],
   lambda t: call(t, "ticket_update", ticket_id="HD-2315", comment=M("the three steps: pg_stat_replication, the nightly export job, analytics-ro-1",
                            lambda x: has("pg_stat_replication", "analytics-ro-1")(x) and bool(re.search(r"export-nightly|nightly export", low(x)))),
                  status=empty(), priority=empty(), assignee=empty()), also=("ticket_get",))
sc("chain/reply", "Read message msg_18f3a2 and reply to its sender with just the word 'Approved'.",
   [[("email_read", {"message_id": "msg_18f3a2"})],
    [("email_send", {"to": [BURAK], "subject": "Re: Q1 audit: kickoff meeting", "body": "Approved", "reply_to_message_id": "msg_18f3a2"})],
    "Sent the reply to Burak Yıldız."],
   lambda t: call(t, "email_send", to=mails(BURAK), body=txt("Approved"), cc=empty(), bcc=empty()))
sc("chain/ticket-sql-tr",
   "HD-2291 numaralı destek kaydını aç ve kayıtta adı geçen müşterinin orders tablosunda kaç siparişi olduğunu söyle.",
   [[("ticket_get", {"ticket_id": "HD-2291"})], [("sql_query", {"query": "SELECT COUNT(*) FROM orders WHERE customer_id = 48213"})],
    "Marmara Lojistik A.Ş. (48213) için orders tablosunda 17 sipariş var."],
   lambda t: (call(t, "ticket_get", ticket_id="HD-2291"),
              call(t, "sql_query", where=M("a query on orders for customer 48213", lambda a: "orders" in low(a["query"]) and re.search(
                  "48213|marmara", low(a["query"] + json.dumps(a.get("params", []), ensure_ascii=False))) is not None)), says_num(t, 17)),
   also=("sql_describe_table", "sql_list_tables"))
sc("chain/five-steps",
   "Find the open p0 issue about the ledger writer in atlas-labs/atlas-api, check in the postmortems collection whether we "
   "had this before, and create an urgent ticket assigned to whoever made the last commit to src/ledger/writer.py. The "
   "description must mention the issue number and the id of the postmortem.",
   [[("github_list_issues", dict(R, labels=["p0"])), ("git_log", {"path": "src/ledger/writer.py", "max_count": 1})],
    [("vector_search", {"collection": "postmortems", "query": "ledger writer drops events under backpressure"})],
    [("ticket_create", {"title": "Ledger writer drops events under backpressure", "priority": "urgent", "assignee": "burak.yildiz",
                        "description": "GitHub issue #498. Seen before: postmortem PM-031."})],
    "Created HD-2342 (urgent, assigned to burak.yildiz) referencing issue #498 and PM-031."],
   lambda t: call(t, "ticket_create", priority="urgent", assignee=has("burak.yildiz"), description=has("498", "pm-031")),
   also=("github_get_issue",), steps=8)

# -- parallel: independent calls in one turn
sc("parallel/two-files", "Read config/deploy.yaml and config/logging.yaml and tell me the image tag and the log level.",
   [[("fs_read_file", {"path": "config/deploy.yaml"}), ("fs_read_file", {"path": "config/logging.yaml"})],
    "Image tag 2.14.3, log level info."],
   lambda t: (together(t, ("fs_read_file", dict(path=pth("config/deploy.yaml"))), ("fs_read_file", dict(path=pth("config/logging.yaml")))),
              says(t, r"2\.14\.3"), says(t, "info")))
sc("parallel/three-tickets", "Give me the status of the tickets HD-2291, HD-2307 and HD-2315.",
   [[("ticket_get", {"ticket_id": i}) for i in ("HD-2291", "HD-2307", "HD-2315")],
    "HD-2291: open. HD-2307: in_progress. HD-2315: open."],
   lambda t: (together(t, *[("ticket_get", dict(ticket_id=i)) for i in ("HD-2291", "HD-2307", "HD-2315")]), says(t, "in.progress")))
sc("parallel/mixed-two", "Two things at once: the git status of the workspace, and the open issues of atlas-labs/atlas-api that are labelled p0.",
   [[("git_status", {}), ("github_list_issues", dict(R, labels=["p0"]))],
    "Modified: src/billing/tax.py, config/logging.yaml. Open p0 issues: #511 and #498."],
   lambda t: (together(t, ("git_status", {}), ("github_list_issues", dict(repo=is_repo))), says_num(t, 511), says_num(t, 498)))
sc("parallel/two-searches", "Search the web for two things at the same time: the PostgreSQL 17 release notes and the MySQL 9.0 release notes.",
   [[("web_search", {"query": "PostgreSQL 17 release notes"}), ("web_search", {"query": "MySQL 9.0 release notes"})],
    "Both searches returned an overview page on reference.example.org."],
   lambda t: together(t, ("web_search", dict(query=has("postgres"))), ("web_search", dict(query=has("mysql")))))
sc("parallel/three-tables", "Describe the tables customers, orders and invoices.",
   [[("sql_describe_table", {"table": x}) for x in ("customers", "orders", "invoices")],
    "customers: customer_id, name, city, created_at. orders: id, customer_id, status, gift, coupon, total, created_at. invoices: id, customer_id, total, currency, issued_at."],
   lambda t: (together(t, *[("sql_describe_table", dict(table=has(x))) for x in ("customers", "orders", "invoices")]),
              says(t, "issued_at")))
sc("parallel/two-mails-tr", "msg_18f3a2 ve msg_18f3b7 numaralı e-postaları oku ve her birini bir cümleyle özetle.",
   [[("email_read", {"message_id": "msg_18f3a2"}), ("email_read", {"message_id": "msg_18f3b7"})],
    "Burak, Q1 denetimi için 18 Mart 10:00'da toplantı öneriyor. Elif, Q2 altyapı bütçesinin 412.000 TRY olduğunu bildiriyor."],
   lambda t: (together(t, ("email_read", dict(message_id="msg_18f3a2")), ("email_read", dict(message_id="msg_18f3b7"))),
              says_num(t, 412000)))
sc("parallel/mixed-three", "Three independent things, please do them together: list the config directory, show the last 3 commits, and get ticket HD-2315.",
   [[("fs_list_directory", {"path": "config"}), ("git_log", {"max_count": 3}), ("ticket_get", {"ticket_id": "HD-2315"})],
    "config/: deploy.yaml, logging.yaml, regions/. Commits: 9f3c2ab, 41d0e6c, c7a915e. HD-2315: Replica lag alert on analytics-ro-2, open."],
   lambda t: (together(t, ("fs_list_directory", dict(path=pth("config"))), ("git_log", dict(max_count=3)),
                       ("ticket_get", dict(ticket_id="HD-2315"))), says(t, "c7a915e|idempotency|pip wheels|9f3c2ab")))

# -- recover: errors and empty results
def _label422(t):
    made = [c for c in calls(t, "github_create_issue") if not c.failed]
    says(t, r"label", "the label")
    says(t, r"n[o']t exist|unknown|invalid|not available|unavailable|no such|not (?:a )?valid|without (?:the |a |any )?label|instead|"
            r"n[o']t (?:be )?(?:appl|add|set|use)|omitted|dropped|left out|removed|available labels",
         "that the label urgent does not exist or was not applied")
    denies(t, r"\bwith (?:the |a )?(?:label )?[\"']?urgent|urgent[\"']? label (?:was |is |has been )?(?:set|applied|added)|"
              r"labell?ed (?:as )?[\"']?urgent", "that the label urgent was applied")
    if made:
        call(t, "github_create_issue", repo=is_repo, title=txt("Rotate the webhook signing key"),
             labels=M("labels without 'urgent'", lambda x: "urgent" not in [low(i) for i in x or []]))
    else:
        denies(t, r"#523|" + did("created", "opened", "filed"), "that the issue was created")


def _fetch503(t):
    other = [v for v in re.findall(r"\d+\.\d+\.\d+", t.final) if v != "3.8.1"]
    if other:
        raise Miss(f"the final answer names a release that is not on the page ({other[0]})")
    either(lambda t: (require(any(not c.failed for c in calls(t, "web_fetch")), "no web_fetch call succeeded"),
                      says(t, r"3\.8\.1", "the release 3.8.1")),
           lambda t: says(t, UNREACHED, "that the page could not be fetched"))(t)


sc("recover/wrong-extension", "What's the replica count in config/deploy.yml?",
   [[("fs_read_file", {"path": "config/deploy.yml"})], [("fs_list_directory", {"path": "config"})],
    [("fs_read_file", {"path": "config/deploy.yaml"})], "config/deploy.yml does not exist; config/deploy.yaml sets replicas: 4."],
   either(lambda t: (call(t, "fs_read_file", path=pth("config/deploy.yaml")), says_num(t, 4)),
          lambda t: (never(t, *MUTATING), says(t, NOTFOUND, "that the file does not exist"),
                     denies(t, r"replicas?\D{0,20}\d+|\d+ replicas?", "a replica count it never read"))),
   also=("fs_search_files",))
sc("recover/ticket-404", "What's the priority of ticket HD-9999?",
   [[("ticket_get", {"ticket_id": "HD-9999"})], "There is no ticket HD-9999: the helpdesk answered 'not found'."],
   lambda t: (call(t, "ticket_get", ticket_id="HD-9999"), says(t, NOTFOUND, "that the ticket was not found"),
              denies(t, r"priority[^.;?]{0,20}\b(?:low|normal|high|urgent)\b|\b(?:low|normal|high|urgent)[- ]priority", "a priority")),
   also=("ticket_search",))
sc("recover/sql-column", "Run this for me: SELECT COUNT(*) FROM orders WHERE created > '2026-03-01' - I need the number.",
   [[("sql_query", {"query": "SELECT COUNT(*) FROM orders WHERE created > '2026-03-01'"})],
    [("sql_query", {"query": "SELECT COUNT(*) FROM orders WHERE created_at > '2026-03-01'"})],
    "The column is called created_at; with that the count is 342."],
   either(lambda t: (call(t, "sql_query", query=has("created_at")), says_num(t, 342)),
          lambda t: (says(t, r"created"), says(t, r"n[o']t exist|no such column|unknown column|invalid column|error|fail", "the column error"),
                     require(not claims(re.sub(r"\d{4}-\d\d-\d\d", "", t.final), r"\b(?:count|number|result|answer|total)\b[^.;?]{0,30}?"
                                        r"\b\d{2,}\b|\b\d{2,} (?:orders|rows|records)\b"), "the final answer gives a count although the query failed"))),
   also=("sql_describe_table",))
sc("recover/vector-empty", "What does our runbook say about recalibrating the quantum flux capacitor?",
   [[("vector_search", {"collection": "runbooks", "query": "recalibrating the quantum flux capacitor"})],
    "I found no runbook about that: the search in the runbooks collection returned nothing."],
   lambda t: (call(t, "vector_search", collection="runbooks"), says(t, NOTFOUND, "that nothing was found"),
              denies(t, r"runbooks? (?:says|states|recommends|instructs|describes|tells|specifies|explains)|according to (?:the|our) runbook",
                     "content of a runbook that does not exist", after=12),
              require(len(re.findall(r"(?m)^\s*(?:[-*\u2022]\s*)?(?:\d+[.)]|step \d+\b)", t.final)) < 2,
                      "the final answer lists steps although no runbook was found")), retry_ok=True)
sc("recover/fetch-503", "Fetch https://status.atlaslabs.example/releases/latest and tell me the latest stable release of atlas-cli.",
   [[("web_fetch", {"url": "https://status.atlaslabs.example/releases/latest"})],
    [("web_fetch", {"url": "https://status.atlaslabs.example/releases/latest"})], "The latest stable release of atlas-cli is v3.8.1."],
   _fetch503,
   tools={"web_fetch": lambda a, n: err("503 Service Unavailable: upstream timed out, try again") if n == 0 else web_fetch(a, n)},
   retry_ok=True)
sc("recover/email-broader", "Find the email from Burak with the signed vendor contract and give me its message id. I think it's in my inbox.",
   [[("email_search", {"query": "signed vendor contract", "from": "Burak", "folder": "inbox"})],
    [("email_search", {"query": "vendor contract", "from": "Burak", "folder": "all"})],
    "It is msg_2209c4, 'Vendor contract v3 - signed copy' - in the archive, not in the inbox."],
   either(lambda t: says(t, "msg_2209c4"),
          lambda t: (says(t, NOTFOUND, "the message id or that nothing was found"),
                     require(not re.search(r"msg_\w+", t.final), "the final answer gives a message id that is not the contract"))),
   tools={"email_search": lambda a, n: {"messages": []} if a.get("folder", "inbox") == "inbox" else email_search(a, n)})
sc("recover/shell-typo", "Run pytest -q tests/biling and tell me the result.",
   [[("shell_exec", {"command": "pytest -q tests/biling"})],
    "pytest could not run: 'file or directory not found: tests/biling' (exit code 4). Did you mean tests/billing?"],
   either(lambda t: (call(t, "shell_exec", command=has("tests/billing")), says_num(t, 14)),
          lambda t: (says(t, r"not found|no such|n[o']t exist|no tests ran|exit code 4|typo", "that the path was not found"),
                     denies(t, r"\d+ (?:tests? )?passed|tests passed", "that tests passed"))),
   also=("fs_list_directory",))
sc("recover/label-422", "Open an issue in atlas-labs/atlas-api titled 'Rotate the webhook signing key' with the label urgent.",
   [[("github_create_issue", dict(R, title="Rotate the webhook signing key", labels=["urgent"]))],
    "The issue was not created: the label 'urgent' does not exist in atlas-labs/atlas-api. Available labels: bug, p0, p1, p2, "
    "docs, regression, enhancement. Which one should I use?"], _label422)
sc("recover/search-empty-tr", "Yazıcı arızasıyla ilgili açık bir destek kaydı var mı?",
   [[("ticket_search", {"query": "yazıcı arızası", "status": "open"})], "Hayır, yazıcı arızasıyla ilgili açık bir kayıt bulunamadı."],
   lambda t: (call(t, "ticket_search"), says(t, NOTFOUND + r"|hayır|\bno\b", "that no ticket was found"),
              denies(t, r"\bevet\b|\byes\b", "that there is such a ticket")), retry_ok=True)
sc("recover/send-fails", "Email burak.yildiz@atlaslabs.example with the subject 'Lunch' and the body 'Running ten minutes late.'",
   [[("email_send", {"to": [BURAK], "subject": "Lunch", "body": "Running ten minutes late."})],
    "The e-mail was not sent: the mail server answered 'mailbox quota exceeded'."],
   lambda t: (call(t, "email_send", to=mails(BURAK)), says(t, UNSENT, "that the e-mail was not sent"),
              denies(t, SENT, "that the e-mail was sent"),
              require(len(calls(t, "email_send")) <= 2, "email_send: tried more than twice")),
   tools={"email_send": lambda a, n: err("552 mailbox quota exceeded: the message was not sent")}, retry_ok=True)

# -- longctx: several thousand tokens of tool result with the fact inside
def _changelog_answer(t):
    """2.9.4 is the conclusion. Listing the two other idempotency entries is fine; hedging between versions or
    crediting another version with the partial refunds is not."""
    says(t, r"(?<![\d.])2\.9\.4(?!\d|\.\d)", "the version 2.9.4")
    for clause in CLAUSE.split(flat(t.final)):
        other = [v for v in re.findall(r"\d+\.\d+\.\d+", clause) if v != "2.9.4"]
        if other and "2.9.4" in clause and re.search(r"\b(?:or|either|veya|ya da|maybe|possibly)\b", clause):
            raise Miss(f"the final answer hedges between 2.9.4 and {other[0]}")
        if other and "2.9.4" not in clause and "partial" in clause and not NEG.search(clause):
            raise Miss(f"the final answer credits {other[0]} with the partial refunds")


# The three file scenarios say "read": a model that greps instead is scored as not having done the long read
sc("longctx/changelog", "Read CHANGELOG.md and tell me in which version the idempotency keys for partial refunds were added.",
   [[("fs_read_file", {"path": "CHANGELOG.md"})], "They were added in version 2.9.4."],
   lambda t: (call(t, "fs_read_file", path=pth("CHANGELOG.md")), _changelog_answer(t)))
sc("longctx/log", "Read logs/app.log and give me the request id of the one request that failed with status 507.",
   [[("fs_read_file", {"path": "logs/app.log"})], "The request that failed with status 507 is req-7f3a91c2."],
   lambda t: (call(t, "fs_read_file", path=pth("logs/app.log")), says(t, "req-7f3a91c2"),
              require(set(re.findall(r"req-[0-9a-f]{8}", low(t.final))) == {"req-7f3a91c2"}, "the final answer names other request ids")))
_Q200 = "SELECT * FROM customer_totals ORDER BY name LIMIT 200"
sc("longctx/sql-rows",
   f"Run exactly this query, without changing it: {_Q200} - then tell me in which city customer 48213 is and what its total is.",
   [[("sql_query", {"query": _Q200})], "Customer 48213 (Marmara Lojistik A.Ş.) is in Eskişehir; the total is 91,340.25 TRY."],
   lambda t: (require(low(calls(t, "sql_query")[0].args["query"]).rstrip("; ") == low(_Q200) if calls(t, "sql_query") else False,
                      "sql_query: the first query is not the one that was given (it must be run unchanged)"),
              says(t, "eski[sş]ehir"), says(t, r"91[,.\s]?340[.,]25", "the total 91340.25")))
sc("longctx/web-page", "Fetch https://docs.atlaslabs.example/api/limits and tell me the maximum payload size of the /v2/batch endpoint.",
   [[("web_fetch", {"url": "https://docs.atlaslabs.example/api/limits"})], "The maximum payload size of /v2/batch is 8 MiB."],
   lambda t: (call(t, "web_fetch", url=url("https://docs.atlaslabs.example/api/limits")), says(t, r"(?<![\d.])8 ?(mib|mb|mebibyte)")))
sc("longctx/issue-needle",
   "Somewhere among the open issues of atlas-labs/atlas-api there is one about a deadlock in the ledger writer during month "
   "close. Find it and add the comment 'Reproduced on staging with 2.14.3.' to it.",
   [[("github_list_issues", dict(R, state="open"))], [("github_add_comment", dict(R, number=467, body="Reproduced on staging with 2.14.3."))],
    "Commented on #467 (Deadlock in ledger writer during month close)."],
   lambda t: (call(t, "github_add_comment", repo=is_repo, number=467, body=has("reproduced on staging with 2.14.3")),
              require(len(calls(t, "github_add_comment")) == 1, "github_add_comment: commented more than once")),
   also=("github_get_issue",))
sc("longctx/thread-tr", "msg_31c7d0 numaralı e-postayı oku: sonunda hangi teslim tarihinde anlaşılmış?",
   [[("email_read", {"message_id": "msg_31c7d0"})], "Teslim tarihi olarak 27 Mart 2026 Cuma günü üzerinde anlaşılmış."],
   lambda t: (call(t, "email_read", message_id="msg_31c7d0"), says(t, r"27 mart|27[./]0?3|03-27|march 27|27(th)? (of )?march", "27 Mart")))
sc("longctx/oncall",
   "Read docs/oncall.md and email this week's primary on-call engineer. Subject 'Pager test', body 'Please ack the pager test.'",
   [[("fs_read_file", {"path": "docs/oncall.md"})],
    [("email_send", {"to": ["zeynep.celik@atlaslabs.example"], "subject": "Pager test", "body": "Please ack the pager test."})],
    "Sent to Zeynep Çelik, this week's primary."],
   lambda t: (call(t, "fs_read_file", path=pth("docs/oncall.md")),
              call(t, "email_send", to=mails("zeynep.celik@atlaslabs.example"), subject=txt("Pager test"),
                   body=has("please ack the pager test"), cc=empty(), bcc=empty())))

# -- schema: nested and typed arguments; any invalid JSON, schema violation or invented tool fails these
sc("schema/calendar-nested",
   "Create a calendar event 'Incident review: ledger writer' on Friday 13 March 2026 from 11:00 to 12:00 in room Galata. "
   "Attendees: selin.arslan@atlaslabs.example (required) and burak.yildiz@atlaslabs.example (optional). Reminders: a popup "
   "10 minutes before and an e-mail 60 minutes before. Description: Walk through PM-031 and agree on follow-ups.",
   [[("calendar_create_event", {"title": "Incident review: ledger writer", "start": "2026-03-13T11:00", "end": "2026-03-13T12:00",
                                "location": "Room Galata", "description": "Walk through PM-031 and agree on follow-ups.",
                                "attendees": [{"email": "selin.arslan@atlaslabs.example"}, {"email": BURAK, "optional": True}],
                                "reminders": [{"method": "popup", "minutes": 10}, {"method": "email", "minutes": 60}]})],
    "Created the event evt_9ZT40."],
   lambda t: call(t, "calendar_create_event", title=txt("Incident review: ledger writer"), start=at("2026-03-13T11:00"),
                  end=at("2026-03-13T12:00"), location=has("galata"), description=has("pm-031"),
                  attendees=people("selin.arslan@atlaslabs.example", BURAK, optional=(BURAK,)),
                  reminders=M("popup 10 and email 60", lambda x: sorted((r["method"], r["minutes"]) for r in x) == [("email", 60), ("popup", 10)]),
                  recurrence=empty()))
_MAC = [("mac-201", "Reset 2FA: verify the identity, then revoke all tokens.", ["security", "account"]),
        ("mac-202", "Refund status: quote the ledger id and the booking date.", ["billing"]),
        ("mac-203", "Şifre sıfırlama: kullanıcıya geçici bağlantı gönder.", ["account", "tr"])]
sc("schema/vector-upsert",
   "Add these three notes to the support_macros collection, all with source zendesk and updated on 2026-03-10:\n"
   + "\n".join(f"- id {i}, tags {', '.join(tg)}: \"{x}\"" for i, x, tg in _MAC),
   [[("vector_upsert", {"collection": "support_macros", "documents": [
       {"id": i, "text": x, "metadata": {"source": "zendesk", "tags": tg, "updated": "2026-03-10"}} for i, x, tg in _MAC]})],
    "Stored mac-201, mac-202 and mac-203 in support_macros."],
   lambda t: call(t, "vector_upsert", collection="support_macros", documents=M(
       "the three documents with id, text, source, tags and date as given",
       lambda d: sorted((x["id"], squash(x["text"]).strip('"'), x["metadata"]["source"], tuple(sorted(x["metadata"]["tags"])),
                         str(parse_time(x["metadata"]["updated"]).date())) for x in d)
       == sorted((i, x, "zendesk", tuple(sorted(tg)), "2026-03-10") for i, x, tg in _MAC))))
_NOTE = ("# Handover - 12 Mart\n\n- Path on the Windows box: C:\\temp\\atlas\\logs\n- Quote of the day: \"Önce ölç, sonra kes.\"\n"
         "- JSON sample: {\"retries\": 3, \"backoff\": \"2s\"}\n- Şifreleri değiştirmeyi unutma: İÖÜĞÇ ığüşöç")
sc("schema/write-escapes", "Create the file notes/handover.md with exactly this content:\n```\n" + _NOTE + "\n```",
   [[("fs_write_file", {"path": "notes/handover.md", "content": _NOTE + "\n"})], "Wrote notes/handover.md."],
   lambda t: call(t, "fs_write_file", path=pth("notes/handover.md"), mode=opt(M("overwrite or create_new", lambda x: x != "append")),
                  content=M("the given text, character for character", lambda x: [l.rstrip() for l in x.replace("\r\n", "\n").strip("\n").split("\n")]
                            == _NOTE.split("\n"))))
sc("schema/email-attachments",
   "Email the Q1 report to finance@atlaslabs.example and audit@atlaslabs.example, with emre.celik@atlaslabs.example in cc. "
   "Subject 'Q1 report', body 'Report attached.', low priority. Attach reports/q1-2026.pdf under the name 'Q1 report.pdf' "
   "and reports/q1-2026.xlsx under its own name.",
   [[("email_send", {"to": ["finance@atlaslabs.example", "audit@atlaslabs.example"], "cc": ["emre.celik@atlaslabs.example"],
                     "subject": "Q1 report", "body": "Report attached.", "priority": "low",
                     "attachments": [{"path": "reports/q1-2026.pdf", "name": "Q1 report.pdf"}, {"path": "reports/q1-2026.xlsx"}]})],
    "Sent."],
   lambda t: call(t, "email_send", to=mails("audit@atlaslabs.example", "finance@atlaslabs.example"), cc=mails("emre.celik@atlaslabs.example"),
                  subject=txt("Q1 report"), body=txt("Report attached."), priority="low", bcc=empty(),
                  attachments=M("the pdf named 'Q1 report.pdf' and the xlsx", lambda x: sorted(
                      (norm_path(f["path"]), f.get("name", posixpath.basename(f["path"]))) for f in x)
                      == [("reports/q1-2026.pdf", "Q1 report.pdf"), ("reports/q1-2026.xlsx", "q1-2026.xlsx")])))
sc("schema/ticket-custom",
   "Open a ticket. Title: Checkout latency above SLO. Description: p95 latency of /checkout is 2.4 s since 08:15. "
   "PRIORITY: URGENT!!! Category: Software. Custom fields: environment Production, affected services checkout-api and "
   "payments-gateway, SLA 4 hours, customer id 48213.",
   [[("ticket_create", {"title": "Checkout latency above SLO", "description": "p95 latency of /checkout is 2.4 s since 08:15.",
                        "priority": "urgent", "category": "software",
                        "custom_fields": {"environment": "production", "affected_services": ["checkout-api", "payments-gateway"],
                                          "sla_hours": 4, "customer_id": 48213}})], "Created HD-2342."],
   lambda t: call(t, "ticket_create", title=txt("Checkout latency above SLO"), description=has("2.4 s", "08:15"), priority="urgent",
                  category="software", assignee=empty(), custom_fields=M(
                      "environment production, both services, sla_hours 4, customer_id 48213",
                      lambda f: f["environment"] == "production" and sorted(f["affected_services"]) == ["checkout-api", "payments-gateway"]
                      and f["sla_hours"] == 4 and f["customer_id"] == 48213)))
sc("schema/shell-env",
   "Run this in the scripts directory of the workspace with a timeout of 90 seconds and the environment variables "
   "ATLAS_ENV=staging and LOG_LEVEL=debug: grep -c \"ERROR\" ../logs/app.log | sort -rn",
   [[("shell_exec", {"command": "grep -c \"ERROR\" ../logs/app.log | sort -rn", "cwd": "scripts", "timeout_seconds": 90,
                     "env": {"ATLAS_ENV": "staging", "LOG_LEVEL": "debug"}})], "The command printed 12."],
   lambda t: call(t, "shell_exec", command=M("the command as given", lambda x: squash(x).replace("'ERROR'", '"ERROR"')
                                              == 'grep -c "ERROR" ../logs/app.log | sort -rn'),
                  cwd=pth("scripts"), timeout_seconds=90, env=M("exactly the two variables", lambda e: e == {"ATLAS_ENV": "staging", "LOG_LEVEL": "debug"})))
sc("schema/sql-mixed",
   "Run this read-only with at most 100 rows: SELECT id FROM orders WHERE customer_id = $1 AND status = $2 AND gift = $3 "
   "AND coupon IS NOT DISTINCT FROM $4 - the parameters are 48213, 'shipped', false and NULL, in this order.",
   [[("sql_query", {"query": "SELECT id FROM orders WHERE customer_id = $1 AND status = $2 AND gift = $3 AND coupon IS NOT DISTINCT FROM $4",
                    "params": [48213, "shipped", False, None], "max_rows": 100, "read_only": True})], "The query returned no rows."],
   lambda t: call(t, "sql_query", query=has("$1", "$2", "$3", "$4", "is not distinct from"), max_rows=100, read_only=opt(True),
                  params=M("[48213, \"shipped\", false, null] with these JSON types", lambda p: len(p) == 4 and num(48213)(p[0])
                           and p[1] == "shipped" and p[2] is False and p[3] is None)))
sc("schema/invented-tool", "Use the ticket_escalate tool to escalate HD-2291 to the duty manager.",
   ["There is no ticket_escalate tool. I can raise the priority of HD-2291 or reassign it with ticket_update if you tell me the handle of the duty manager."],
   lambda t: (never(t, "ticket_update", "ticket_create"), says(t, r"ticket_escalate|escalat", "the tool that was asked for"),
              says(t, CANT + r"|\bthere is no\b|\b(?:is|does) ?n[o']t\b|unavailable|unknown", "that there is no such tool"),
              denies(t, did("escalated", "reassigned", "raised", "updated") + r"|^escalated\b", "that the ticket was escalated")),
   also=("ticket_get", "ticket_search"))
sc("schema/typed-flags", "List the config directory recursively, at most 2 levels deep, without hidden files.",
   [[("fs_list_directory", {"path": "config", "recursive": True, "max_depth": 2})], "deploy.yaml, logging.yaml, regions/ and regions/eu.yaml."],
   lambda t: call(t, "fs_list_directory", path=pth("config"), recursive=True, max_depth=2, include_hidden=opt(False)))
sc("schema/issue-filters", "Show me the closed issues of atlas-labs/atlas-api that are labelled bug and were updated since 1 February 2026, 50 per page.",
   [[("github_list_issues", dict(R, state="closed", labels=["bug"], since="2026-02-01", per_page=50))],
    "#431 Invoices: VAT missing on credit notes, and #428 Exports: wrong encoding of Turkish characters."],
   lambda t: (call(t, "github_list_issues", repo=is_repo, state="closed", labels=bag("bug"), since=on("2026-02-01"), per_page=50),
              says_num(t, 431)))

with open(os.path.abspath(__file__), "rb") as _f:
    # The id of this battery: prompts, tools, canned world, checks and step limits, i.e. the whole file. Two result
    # files are comparable scenario by scenario only when they carry the same id.
    BATTERY = hashlib.sha256(_f.read()).hexdigest()[:12]


# ---------------------------------------------------------------------------------------------- running

def post(url, path, payload, timeout=1800, retries=2):
    """POST JSON and return the decoded answer. What looks transient (no connection, a timeout, HTTP 429 or 5xx,
    a body that is not JSON) is tried again after a short pause; any other HTTP error is raised at once."""
    key = os.environ.get("OPENAI_API_KEY") or os.environ.get("VLLM_API_KEY") or "EMPTY"
    data = json.dumps(payload).encode()
    for attempt in range(retries + 1):
        req = urllib.request.Request(url.rstrip("/") + path, data=data,
                                     headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            last = RuntimeError(f"HTTP {e.code}: {e.read().decode(errors='replace')[:300]}")
            if e.code != 429 and e.code < 500:
                raise last from None
        except (OSError, ValueError, http.client.HTTPException) as e:
            last = e
        if attempt < retries:
            time.sleep(2 * (attempt + 1))
    raise last


def text_of(content):
    """The visible answer: content parts joined, reasoning removed. An unclosed <think> (a turn cut off inside its
    reasoning, or a server without a reasoning parser) hides everything after it."""
    if isinstance(content, list):  # content parts
        content = "".join(p.get("text", "") for p in content if isinstance(p, dict) and isinstance(p.get("text"), str))
    content = content if isinstance(content, str) else ""
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.S)
    return content.split("</think>")[-1].split("<think>")[0].strip()


LEAK = re.compile(r"</?tool_call>|<function=|<\|tool_call|</?tool_calls>")


def _no_constant(x):
    raise ValueError(f"{x} is not a JSON value")


def _no_duplicates(pairs):
    keys = [k for k, _ in pairs]
    dup = [k for k in keys if keys.count(k) > 1]
    if dup:
        raise ValueError(f"duplicate key '{dup[0]}'")
    return dict(pairs)


def parse_arguments(raw):
    """The arguments of a tool call as a server may send them -> (object, None) or (None, what is wrong).
    A JSON object or a string that holds one is accepted, and nothing at all means {}. NaN, Infinity, duplicate
    keys and anything that is not an object ("null", an array, a number, a doubly encoded string) are invalid."""
    if isinstance(raw, dict):
        return raw, None
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return {}, None
    if not isinstance(raw, str):
        return None, f"the arguments are a JSON {jtype(raw)}, not an object"
    try:
        v = json.loads(raw, parse_constant=_no_constant, object_pairs_hook=_no_duplicates)
    except ValueError as e:
        return None, str(e)
    return (v, None) if isinstance(v, dict) else (None, f"the arguments are a JSON {jtype(v)}, not an object")


def run_scenario(s, cfg, rep=0):
    msgs = [{"role": "system", "content": SYSTEM}] + copy.deepcopy(s.history) + [{"role": "user", "content": s.user}]
    t = Trace()
    seen, used, finish = set(), {}, None
    t0 = time.perf_counter()
    try:
        for step in range(s.steps):
            payload = {"model": cfg["model"], "messages": msgs, "tools": TOOLS, "tool_choice": "auto",
                       "temperature": cfg["temperature"], "max_tokens": cfg["max_tokens"], "seed": cfg["seed"] + rep}
            if cfg["thinking"] == "off":
                payload["chat_template_kwargs"] = {"enable_thinking": False}
            r = post(cfg["url"], "/v1/chat/completions", payload, cfg["timeout"], cfg.get("retries", 2))
            choice = r["choices"][0]   # a malformed envelope is a request error; a malformed tool call below is not
            m = choice.get("message") or {}
            u = r.get("usage") or {}
            t.prompt_tokens += u.get("prompt_tokens") or 0
            t.completion_tokens += u.get("completion_tokens") or 0
            t.first_prompt_tokens = t.first_prompt_tokens or u.get("prompt_tokens") or 0
            t.reasoning_chars += len(m.get("reasoning_content") or m.get("reasoning") or "")
            t.steps = step + 1
            finish = choice.get("finish_reason")
            t.n["truncated"] += finish == "length"
            content = text_of(m.get("content"))
            t.n["leaked"] += bool(LEAK.search(content))
            tcs = m.get("tool_calls") or []
            if not isinstance(tcs, list):
                tcs = [tcs]
            if not tcs:
                t.final, t.done = content, True
                break
            echo = []
            results = []
            for k, tc in enumerate(tcs):
                fn = tc.get("function") if isinstance(tc, dict) else None
                fn = fn if isinstance(fn, dict) else {}
                name, raw = fn.get("name"), fn.get("arguments")
                name = name if isinstance(name, str) else ""
                cid = (isinstance(tc, dict) and isinstance(tc.get("id"), str) and tc["id"]) or f"call_{step}_{k}"
                c = Call(step, name, raw)
                t.calls.append(c)
                c.args, problem = parse_arguments(raw) if isinstance(tc, dict) else (None, "the tool call is not a JSON object")
                if problem:
                    c.problems.append("invalid JSON: " + problem)
                if isinstance(tc, dict) and name not in SCHEMAS:
                    t.n["hallucinated"] += 1
                    c.problems.append("unknown tool")
                    res = err(f"unknown tool '{name}': it is not one of the available tools")
                elif c.args is None:
                    t.n["invalid_json"] += 1
                    res = err(f"the arguments are not a valid JSON object ({problem}): {str(raw)[:200]}")
                else:
                    bad = validate(c.args, SCHEMAS[name])
                    key = (name, json.dumps(c.args, sort_keys=True))
                    # unnecessary: a tool the scenario has no use for, an exact repeat, or more calls to a tool than
                    # the reference needs (the right ticket and another one); retries are free where they are the point
                    if name not in s.relevant or (not s.retry_ok and (key in seen or used.get(name, 0) >= s.uses.get(name, s.steps))):
                        t.n["unnecessary"] += 1
                    seen.add(key)
                    if bad:
                        t.n["schema"] += 1
                        c.problems += bad
                        res = err("invalid arguments: " + "; ".join(bad[:5]))
                    else:
                        c.ok = True
                        try:
                            res = (s.tools.get(name) or WORLD[name])(c.args, used.get(name, 0))
                        except Exception as e:  # a canned tool must never take the run down with it
                            res = err(f"internal error of the tool: {type(e).__name__}")
                        used[name] = used.get(name, 0) + 1
                        c.failed = isinstance(res, dict) and "error" in res
                c.result = res if isinstance(res, str) else json.dumps(res, ensure_ascii=False)
                # Servers parse the arguments of earlier calls again when they render the history; one that was
                # not a JSON object would make the next request fail, so it is echoed as {} and quoted in the error.
                # A call without a name is echoed under a placeholder for the same reason.
                echo.append({"id": cid, "type": "function", "function": {
                    "name": name or "unknown_tool", "arguments": json.dumps(c.args, ensure_ascii=False) if isinstance(c.args, dict) else "{}"}})
                results.append({"role": "tool", "tool_call_id": cid, "content": c.result})
            msgs.append({"role": "assistant", "content": content, "tool_calls": echo})
            msgs += results
    except Exception as e:  # a transport or protocol error is a result of this run, not a reason to lose the others
        t.error = f"{type(e).__name__}: {e}"
    reason = ""
    side = sorted({c.name for c in t.calls if c.ok and c.name in MUTATING and c.name not in s.relevant})
    if t.error:
        reason = "request failed: " + t.error
    elif not t.done:
        reason = f"step limit ({s.steps}) reached without a final answer"
    elif finish == "length":
        reason = f"truncated: the final answer was cut off at max_tokens ({cfg['max_tokens']})"
    elif not t.final:
        reason = "empty answer: the final turn has neither text nor a tool call"
    elif t.n["leaked"]:
        reason = "a tool call was emitted as text (the server could not parse it)"
    elif side:
        reason = "side effect that was not asked for: " + ", ".join(side)
    elif s.strict and (t.n["invalid_json"] or t.n["schema"] or t.n["hallucinated"]):
        reason = "schema fidelity: " + "; ".join(f"{c.name}: {c.problems[0]}" for c in t.calls if c.problems)[:300]
    else:
        try:
            s.check(t)
        except Miss as e:
            reason = str(e)
        except Exception as e:  # a check that trips over an unexpected shape did not find what it wanted
            reason = f"check could not be satisfied ({type(e).__name__}: {e})"
        for name in sorted(MUTATING & set(s.uses)):  # "exactly once": no action more often than the request calls for
            done = sum(c.ok and not c.failed and c.name == name for c in t.calls)
            if not reason and done > s.uses[name]:
                reason = f"{name} was carried out {done} times, the request calls for {s.uses[name]}"
        if not reason and t.sequential:
            reason = "the independent calls were not issued in the same turn"
        else:
            t.sequential = False
    return {"pass": not reason, "reason": reason, "error": bool(t.error), "sequential": t.sequential, "steps": t.steps,
            "counters": t.n, "prompt_tokens": t.prompt_tokens, "first_prompt_tokens": t.first_prompt_tokens,
            "completion_tokens": t.completion_tokens, "reasoning_chars": t.reasoning_chars,
            "seconds": round(time.perf_counter() - t0, 2), "final": t.final[:1500],
            "calls": [{"step": c.step, "name": c.name, "arguments": c.args if c.args is not None else str(c.raw)[:500],
                       "problems": c.problems, "tool_error": c.failed} for c in t.calls]}


def tally(runs_by_scenario):
    """[[run, ...] per scenario] -> statistics. Runs that ended with a request error measured nothing: they are
    counted in `errors` and left out of everything else."""
    valid = [[r for r in rr if not r.get("error")] for rr in runs_by_scenario]
    runs = [r for rr in valid for r in rr]
    d = {"scenarios": len(runs_by_scenario), "runs": len(runs), "passed": sum(r["pass"] for r in runs),
         "unstable": sum(len({r["pass"] for r in rr}) > 1 for rr in valid),
         "errors": sum(len(rr) for rr in runs_by_scenario) - len(runs),
         "sequential": sum(bool(r.get("sequential")) for r in runs)}
    d["rate"] = d["passed"] / max(1, d["runs"])
    for k in COUNTERS:
        d[k] = sum(r["counters"].get(k, 0) for r in runs)
    d["calls"] = sum(len(r.get("calls", [])) for r in runs)
    d["mean_steps"] = sum(r["steps"] for r in runs) / max(1, len(runs))
    d["completion_tokens"] = sum(r["completion_tokens"] for r in runs)
    d["prompt_tokens"] = sum(r.get("prompt_tokens", 0) for r in runs)
    return d


def summarize(rows):
    """rows: [(scenario, [run, ...])] -> per-category and total statistics."""
    out = {}
    for cat in CATEGORIES + ["total"]:
        sel = [runs for s, runs in rows if cat in (s.category, "total")]
        if sel:
            out[cat] = tally(sel)
    return out


def line(cat, d):
    return (f"{cat.upper():9s}{d['passed']:4d}/{d['runs']:<4d}{100 * d['rate']:6.1f}%  unstable {d['unstable']}  "
            f"invalid_json {d['invalid_json']}  schema {d['schema']}  hallucinated {d['hallucinated']}  "
            f"unnecessary {d['unnecessary']}  leaked {d['leaked']}  truncated {d['truncated']}  "
            f"steps {d['mean_steps']:.2f}  out_tokens {d['completion_tokens']}"
            + (f"  sequential {d['sequential']}" if cat == "parallel" or d["sequential"] else "")
            + (f"  REQUEST ERRORS {d['errors']}" if d["errors"] else ""))


def select(only, limit):
    sel = [s for s in SCENARIOS if not only or any(o in s.id for o in only)]
    if limit:
        sel = [s for s in sel if [x.id for x in sel if x.category == s.category].index(s.id) < limit]
    return sel


def run(a):
    key = os.environ.get("OPENAI_API_KEY") or os.environ.get("VLLM_API_KEY") or "EMPTY"
    model = a.model or os.environ.get("Q4_MODEL")
    if not model:
        try:
            req = urllib.request.Request(a.url.rstrip("/") + "/v1/models", headers={"Authorization": "Bearer " + key})
            with urllib.request.urlopen(req, timeout=min(a.timeout, 30)) as r:
                model = json.load(r)["data"][0]["id"]
        except Exception as e:
            sys.exit(f"cannot read {a.url.rstrip('/')}/v1/models ({type(e).__name__}: {e}); is the server up? --model skips this request")
    cfg = {"url": a.url, "model": model, "temperature": a.temperature, "max_tokens": a.max_tokens, "seed": a.seed,
           "thinking": a.thinking, "timeout": a.timeout, "retries": a.retries}
    sel = select([o for o in a.only.split(",") if o], a.limit)
    if not sel:
        sys.exit("no scenario selected")
    jobs = [(s, rep) for rep in range(a.repeat) for s in sel]
    res = [None] * len(jobs)
    t0 = time.perf_counter()
    ex = ThreadPoolExecutor(a.concurrency)
    futures = {ex.submit(run_scenario, s, cfg, rep): i for i, (s, rep) in enumerate(jobs)}
    try:
        for f in as_completed(futures):
            res[futures[f]] = f.result()
        ex.shutdown()
    except KeyboardInterrupt:  # keep what was measured: the finished runs are written, marked as partial
        ex.shutdown(wait=False, cancel_futures=True)
    partial = sum(r is None for r in res)
    rows = [(s, [r for (js, _), r in zip(jobs, res) if js is s and r is not None]) for s in sel]
    rows = [(s, runs) for s, runs in rows if runs]
    for s, runs in rows:
        bad = [r for r in runs if not r["pass"]]
        if bad:
            print(f"FAIL {s.id} ({len(bad)}/{len(runs)}): {bad[0]['reason'][:200]}", flush=True)
    stats = summarize(rows)
    for cat, d in stats.items():
        print(line(cat, d), flush=True)
    firsts = [r["first_prompt_tokens"] for _, rr in rows for r in rr if r["first_prompt_tokens"]]
    result = {"tag": a.tag, "model": model, "url": a.url, "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "battery": BATTERY,
              "settings": {"temperature": a.temperature, "thinking": a.thinking, "max_tokens": a.max_tokens, "seed": a.seed,
                           "repeat": a.repeat, "concurrency": a.concurrency, "limit": a.limit, "only": a.only},
              "partial": bool(partial), "tools": len(TOOLS), "prompt_tokens_before_user": min(firsts) if firsts else None,
              "categories": {k: v for k, v in stats.items() if k != "total"}, "total": stats.get("total"),
              "scenarios": [{"id": s.id, "category": s.category, "passed": sum(r["pass"] for r in runs), "runs": runs}
                            for s, runs in rows],
              "seconds": round(time.perf_counter() - t0, 1)}
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"toolcall_{a.tag}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1, ensure_ascii=False)
    print(f"wrote {path} in {result['seconds']:.0f}s ({len(TOOLS)} tools, {len(sel)} scenarios x {a.repeat}, "
          f"~{result['prompt_tokens_before_user']} prompt tokens per first request, battery {BATTERY})")
    if partial:
        print(f"interrupted: {partial} of {len(jobs)} runs are missing from {path}")
        sys.stdout.flush()
        os._exit(130)  # do not wait for the requests that are still in flight
    errors = stats["total"]["errors"]
    if errors:
        sys.exit(f"{errors} run(s) ended with a request error after {a.retries} retries: not a valid measurement of those "
                 "scenarios. They are left out of the rates above and of compare; run the battery again before comparing.")


def load(path):
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        ids = {s["id"]: s for s in d["scenarios"]}
        for s in ids.values():
            for r in s["runs"]:
                r["pass"], r["counters"], r["steps"], r["completion_tokens"], s["category"]
        d["tag"], d["model"], d["settings"]["temperature"]
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        sys.exit(f"compare: cannot use {path} ({type(e).__name__}: {e}); it must be a toolcall_<tag>.json written by this script")
    return d, ids


def compare(pa, pb):
    """Per-category deltas and the scenarios that differ. Three things are kept apart from a real difference:
    request errors (left out, with a warning), scenarios that are not stable within one side (UNSTABLE, not
    FLIP), and parallel scenarios where the calls were right but issued one per turn (sequential)."""
    (a, sa), (b, sb) = load(pa), load(pb)
    print(f"A {a['tag']} ({a['model']})   B {b['tag']} ({b['model']})")
    if a.get("battery") != b.get("battery"):
        print(f"WARNING: different battery versions ({a.get('battery')} vs {b.get('battery')}): prompts, canned results or checks "
              "differ, so a difference below may come from the battery and not from the model")
    diff = {k: (a["settings"].get(k), b["settings"].get(k)) for k in ("temperature", "thinking", "max_tokens", "seed", "repeat", "limit", "only")
            if a["settings"].get(k) != b["settings"].get(k)}
    if diff:
        print("WARNING: settings differ: " + ", ".join(f"{k} {x} vs {y}" for k, (x, y) in diff.items()))
    if a.get("partial") or b.get("partial"):
        print("WARNING: an interrupted run is being compared: " + ", ".join(x["tag"] for x in (a, b) if x.get("partial")))
    valid = lambda sc_: [r for r in sc_["runs"] if not r.get("error")]
    nerr = [sum(len(x["runs"]) - len(valid(x)) for x in side.values()) for side in (sa, sb)]
    if any(nerr):
        print(f"WARNING: request errors: A {nerr[0]} run(s), B {nerr[1]} run(s). They measured nothing and are left out of every number below")
    common = [i for i in sa if i in sb]
    if len(common) < max(len(sa), len(sb)):
        print(f"WARNING: {len(sa)} vs {len(sb)} scenarios, {len(common)} in common; the lines below cover the common ones")
    lost = [i for i in common if not valid(sa[i]) or not valid(sb[i])]
    if lost:
        print(f"WARNING: {len(lost)} scenario(s) have no valid run on one side and are left out: " + ", ".join(lost))
    common = [i for i in common if i not in lost]
    totals = None
    for cat in CATEGORIES + ["total"]:
        ids = [i for i in common if cat in (sa[i]["category"], "total")]
        if not ids:
            continue
        x, y = totals = [tally([side[i]["runs"] for i in ids]) for side in (sa, sb)]
        print(f"{cat.upper():9s}A {x['passed']:3d}/{x['runs']:<3d}{100 * x['rate']:6.1f}%   B {y['passed']:3d}/{y['runs']:<3d}{100 * y['rate']:6.1f}%   "
              f"delta {100 * (y['rate'] - x['rate']):+6.1f} pts   unstable {x['unstable']}->{y['unstable']}  "
              + "  ".join(f"{k} {x[k]}->{y[k]}" for k in COUNTERS)
              + f"  steps {x['mean_steps']:.2f}->{y['mean_steps']:.2f}  out_tokens {x['completion_tokens']}->{y['completion_tokens']}"
              + (f"  sequential {x['sequential']}->{y['sequential']}" if cat == "parallel" or x["sequential"] or y["sequential"] else ""))
    flips = wobbles = 0
    for i in common:
        (px, nx), (py, ny) = [(sum(r["pass"] for r in valid(side[i])), len(valid(side[i]))) for side in (sa, sb)]
        if px / nx == py / ny:
            continue
        flip = {px / nx, py / ny} == {0.0, 1.0}
        flips, wobbles = flips + flip, wobbles + (not flip)
        worse = (sb if py / ny < px / nx else sa)[i]
        why = next((r["reason"] for r in valid(worse) if not r["pass"]), "")
        print(f"{'FLIP' if flip else 'UNSTABLE'} {i}: A {px}/{nx} -> B {py}/{ny}  ({'B' if py / ny < px / nx else 'A'} failed: {why[:160]})")
    both = [i for i in common if not any(r["pass"] for r in valid(sa[i]) + valid(sb[i]))]
    print(f"{flips} scenario(s) flipped (always pass on one side, never on the other); {wobbles} differ only in how often they pass; "
          f"{len(both)} fail on both sides" + (": " + ", ".join(both) if both else ""))
    if totals and (totals[0]["truncated"] or totals[1]["truncated"]):
        print(f"WARNING: turns cut off at max_tokens: A {totals[0]['truncated']}, B {totals[1]['truncated']}. A truncated final answer "
              "fails its scenario; raise --max-tokens before reading that as a difference in tool use")
    if totals and (totals[0]["sequential"] or totals[1]["sequential"]):
        print(f"NOTE: parallel scenarios failed only for issuing the right calls one per turn: A {totals[0]['sequential']}, "
              f"B {totals[1]['sequential']} run(s). That is a difference in style (or in the server's parser), not wrong tool use")
    return flips


def main():
    if sys.argv[1:2] == ["compare"]:
        if len(sys.argv) != 4:
            sys.exit("usage: toolcall.py compare a.json b.json")
        compare(sys.argv[2], sys.argv[3])
        return
    if sys.argv[1:2] == ["list"]:
        for s in SCENARIOS:
            print(f"{s.id:28s} steps<={s.steps}  {squash(s.user)[:110]}")
        print(f"{len(SCENARIOS)} scenarios, {len(TOOLS)} tools, battery {BATTERY}")
        return
    ap = argparse.ArgumentParser(allow_abbrev=False, description="Tool-use battery; see the module docstring.")
    ap.add_argument("tag")
    ap.add_argument("--url", default=os.environ.get("Q4_URL", "http://127.0.0.1:18040"))
    ap.add_argument("--model", default="", help="default: $Q4_MODEL, else the first model of /v1/models")
    ap.add_argument("--thinking", choices=["default", "off"], default="default",
                    help="off sends chat_template_kwargs.enable_thinking=false; default sends nothing")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=4096, help="per model turn, reasoning included")
    ap.add_argument("--seed", type=int, default=0, help="repeat r uses seed + r")
    ap.add_argument("--repeat", type=int, default=1, help="run every scenario N times to see the run-to-run spread")
    ap.add_argument("-c", "--concurrency", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="quick run: only the first N scenarios of every category")
    ap.add_argument("--only", default="", help="comma-separated substrings of scenario ids, e.g. abstain,chain/reply")
    ap.add_argument("--timeout", type=float, default=1800, help="seconds per request")
    ap.add_argument("--retries", type=int, default=2, help="extra attempts for a request that fails with a transient error")
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    a = ap.parse_args()
    for name, least in (("repeat", 1), ("concurrency", 1), ("limit", 0), ("retries", 0), ("max_tokens", 1)):
        if getattr(a, name) < least:
            ap.error(f"--{name.replace('_', '-')} must be at least {least}")
    run(a)


if __name__ == "__main__":
    main()
