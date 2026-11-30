"""Interactive chat against a running nanoinfer server, with no client libraries.

Shows the two things a client actually has to get right:

* **SSE parsing.** Server-sent events are a text protocol: frames are separated by
  a blank line, and each `data:` line carries one JSON object. The terminal frame
  is the literal `[DONE]`. Handling that by hand is ~20 lines, which is the point
  — the server is OpenAI-compatible, not OpenAI-dependent.
* **Streaming output.** Print each delta as it arrives so the user sees tokens
  appear rather than waiting for the whole completion.

Usage:
    # in one terminal
    nanoinfer serve --model-dir models/smollm2-135m

    # in another
    python examples/chat_cli.py --base-url http://127.0.0.1:8000/v1
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request


def stream_chat(base_url: str, model: str, messages: list[dict[str, str]], max_tokens: int):
    """Yield content deltas from /v1/chat/completions."""
    payload = json.dumps(
        {"model": model, "messages": messages, "max_tokens": max_tokens, "stream": True}
    ).encode("utf-8")
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        for raw_line in response:
            line = raw_line.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            data = line[len("data:") :].strip()
            if data == "[DONE]":
                return
            try:
                chunk = json.loads(data)
            except json.JSONDecodeError:
                continue
            if "error" in chunk:
                raise RuntimeError(chunk["error"].get("message", "server error"))
            for choice in chunk.get("choices", []):
                delta = choice.get("delta") or {}
                content = delta.get("content")
                if content:
                    yield content


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="chat with a nanoinfer server")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="smollm2-135m")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--system", default=None, help="optional system prompt")
    args = parser.parse_args(argv)

    messages: list[dict[str, str]] = []
    if args.system:
        messages.append({"role": "system", "content": args.system})

    print("nanoinfer chat — empty line to send, Ctrl-C to quit\n")
    while True:
        try:
            line = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not line:
            continue
        messages.append({"role": "user", "content": line})
        print("llm> ", end="", flush=True)
        collected = []
        try:
            for delta in stream_chat(args.base_url, args.model, messages, args.max_tokens):
                collected.append(delta)
                sys.stdout.write(delta)
                sys.stdout.flush()
        except urllib.error.URLError as exc:
            print(f"\n[cannot reach {args.base_url}: {exc.reason}]")
            return 1
        except RuntimeError as exc:
            print(f"\n[server error: {exc}]")
            return 1
        print()
        messages.append({"role": "assistant", "content": "".join(collected)})


if __name__ == "__main__":
    raise SystemExit(main())
