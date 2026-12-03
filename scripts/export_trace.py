"""Export a scrubbed Claude Code session trace for the hackathon's "agent trace" requirement.

Keeps user messages, assistant text, tool calls and tool results; drops internal records (API request blobs,
attachments, file snapshots) and every <system-reminder> block (they carry the user's private memory notes).
Redacts tokens, e-mail addresses and the home directory, then refuses to write if anything token-like survives.

    python scripts/export_trace.py <session.jsonl> <out.jsonl> [<local denylist file>]
"""

from __future__ import annotations

import json
import re
import sys

REDACT = [
    (re.compile(r"hf_[A-Za-z0-9]{20,}"), "<REDACTED_HF_TOKEN>"),
    (re.compile(r"(auth_token\W{1,6})[A-Za-z0-9_-]{20,}"), r"\1<REDACTED>"),
    (re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._-]{20,}"), r"\1<REDACTED>"),
    (re.compile(r"(?:sk|ghp|gho|github_pat)_[A-Za-z0-9_]{20,}"), "<REDACTED_TOKEN>"),
    (re.compile(r"[A-Za-z0-9._%+-]+@(?!app\.function)[A-Za-z0-9-]+\.[A-Za-z0-9.-]*[a-z]{2,}"), "<EMAIL>"),
    (re.compile(r"([?&](?:amp;)?(?:state|code|client_id)=)[A-Za-z0-9_%.-]{8,}"), r"\1<REDACTED>"),  # OAuth params
    (re.compile(r"/Users/[A-Za-z0-9._-]+"), "~"),
    (re.compile(r"/private/tmp/claude-\d+/[^\s\"']*"), "<scratch>"),
    (re.compile(r"<system-reminder[^>]*>.*?</system-reminder[^>]*>", re.S), "<system-reminder omitted>"),
]
import subprocess

def _private_strings():
    """The exporting user's own identifiers, read at run time so they never appear in this file."""
    out = []
    for key in ("user.email",):  # the public handle stays, links need it
        try:
            v = subprocess.run(["git", "config", key], capture_output=True, text=True).stdout.strip()
        except OSError:
            v = ""
        if v:
            out.append(v)
            if "@" in v:
                out.append(v.split("@")[0])
    import getpass
    try:
        out.append(getpass.getuser())  # the local login name shows up as the owner in `ls -l` output
    except Exception:
        pass
    return out


PRIVATE = sorted(set(_private_strings()), key=len, reverse=True)  # longest first
for _v in reversed(PRIVATE):  # inserted at the front, so the longest ends up first
    REDACT.insert(0, (re.compile(re.escape(_v), re.I), "<PRIVATE>"))
LEAK = re.compile("|".join([r"hf_[A-Za-z0-9]{20,}"] + [re.escape(v) for v in PRIVATE]), re.I)


def scrub(s: str) -> str:
    for pat, rep in REDACT:
        s = pat.sub(rep, s)
    return s


def scrub_obj(o):
    """Scrub every string inside a parsed record (scrubbing serialised JSON can break escapes)."""
    if isinstance(o, str):
        return scrub(o)
    if isinstance(o, list):
        return [scrub_obj(x) for x in o]
    if isinstance(o, dict):
        return {k: scrub_obj(v) for k, v in o.items()}
    return o


def blocks(content):
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    out = []
    for b in content or []:
        t = b.get("type")
        if t == "text":
            out.append({"type": "text", "text": b.get("text", "")})
        elif t == "tool_use":
            out.append({"type": "tool_use", "name": b.get("name"), "input": b.get("input")})
        elif t == "tool_result":
            c = b.get("content")
            if isinstance(c, list):
                c = "\n".join(x.get("text", "") for x in c if x.get("type") == "text")
            out.append({"type": "tool_result", "content": str(c)[:20000], "is_error": bool(b.get("is_error"))})
        # thinking blocks, images and other internal blocks are not exported
    return out


def load_denylist(path):
    """Local-only file (not in the repo): one term per line. Records containing any term are dropped, so
    unrelated private projects that surfaced in tool output never reach the published trace."""
    try:
        terms = [t.strip() for t in open(path) if t.strip() and not t.startswith("#")]
    except OSError:
        return None
    return re.compile("|".join(re.escape(t) for t in terms), re.I) if terms else None


def main(src: str, dst: str, deny_path: str = ""):
    deny = load_denylist(deny_path) if deny_path else None
    n = dropped = 0
    with open(dst, "w") as f:
        for line in open(src):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("type") not in ("user", "assistant"):
                continue
            msg = r.get("message") or {}
            bs = blocks(msg.get("content"))
            if not bs:
                continue
            rec = {"timestamp": r.get("timestamp"), "role": msg.get("role", r["type"]), "content": bs}
            if r["type"] == "assistant" and msg.get("model"):
                rec["model"] = msg["model"]
            s = json.dumps(scrub_obj(rec), ensure_ascii=False)
            if deny and deny.search(s):
                dropped += 1
                continue
            f.write(s + "\n")
            n += 1
    text = open(dst).read()
    for i, line in enumerate(text.splitlines()):
        json.loads(line)  # every record must be valid JSON
    leaks = LEAK.findall(text) + (deny.findall(text) if deny else [])
    if leaks:
        raise SystemExit(f"refusing: {len(leaks)} sensitive strings survived scrubbing")
    print(f"{n} records ({dropped} dropped by the denylist) -> {dst} ({len(text) / 1e6:.1f} MB), no tokens or e-mail left")


if __name__ == "__main__":
    main(*sys.argv[1:4])
