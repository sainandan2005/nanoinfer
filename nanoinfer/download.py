"""Model download helper.

No ``huggingface_hub`` dependency: the Hub's file layout is a plain CDN, so the
three files a nanoinfer checkpoint needs (``config.json``, ``tokenizer.json``,
``tokenizer_config.json``) plus the weights can be fetched with ``urllib``.
Downloads are resumable via HTTP ``Range`` and written to ``.part`` files, because
pulling 270 MB over a flaky connection should not restart from zero.

Gated repositories (Llama 3.2, Gemma) return 401 here. That is deliberate: a
portfolio repo whose quickstart requires an HF token is a portfolio repo nobody
runs.
"""

from __future__ import annotations

import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

HF_BASE = "https://huggingface.co"

#: Short names accepted by ``nanoinfer download --model``.
#: Chosen for CPU serving: a 135M default for speed, a 360M and a 0.5B for the
#: size/throughput scaling study, plus Qwen for architecture coverage.
MODEL_REGISTRY: dict[str, str] = {
    "smollm2-135m": "HuggingFaceTB/SmolLM2-135M-Instruct",
    "smollm2-360m": "HuggingFaceTB/SmolLM2-360M-Instruct",
    "smollm2-1.7b": "HuggingFaceTB/SmolLM2-1.7B-Instruct",
    "qwen2.5-0.5b": "Qwen/Qwen2.5-0.5B-Instruct",
    "qwen2.5-1.5b": "Qwen/Qwen2.5-1.5B-Instruct",
}

CHECKPOINT_FILES = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "model.safetensors",
)


class DownloadError(RuntimeError):
    pass


def resolve_repo(name_or_repo: str) -> str:
    """Accept a short alias (``smollm2-135m``) or a full ``org/name`` repo id."""
    if "/" in name_or_repo:
        return name_or_repo
    try:
        return MODEL_REGISTRY[name_or_repo]
    except KeyError:
        known = ", ".join(sorted(MODEL_REGISTRY))
        raise DownloadError(
            f"unknown model alias {name_or_repo!r}; known aliases: {known}\n"
            f"or pass a full repository id such as 'HuggingFaceTB/SmolLM2-135M-Instruct'"
        ) from None


def _human(num_bytes: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB"):
        if num_bytes < 1024.0 or unit == "GiB":
            return f"{num_bytes:.1f} {unit}"
        num_bytes /= 1024.0
    return f"{num_bytes:.1f} GiB"  # pragma: no cover


def _url(repo: str, filename: str) -> str:
    return f"{HF_BASE}/{repo}/resolve/main/{filename}"


def _remote_size(url: str) -> int:
    request = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "nanoinfer/0.1"})
    with urllib.request.urlopen(request, timeout=30) as response:
        return int(response.headers.get("Content-Length", 0))


def download_file(repo: str, filename: str, dest: Path, *, force: bool = False, quiet: bool = False) -> Path:
    """Download one file with resume, returning the local path."""
    url = _url(repo, filename)
    target = dest / filename
    part = dest / f"{filename}.part"

    if target.exists() and not force:
        if quiet:
            return target
        print(f"  {filename:24s} already present ({_human(target.stat().st_size)})")
        return target

    expected = 0
    try:
        expected = _remote_size(url)
    except urllib.error.HTTPError as exc:
        if exc.code == 401:
            raise DownloadError(
                f"{repo} is a gated repository (HTTP 401). Accept its licence on "
                f"huggingface.co and set HF_TOKEN, or pick an open model such as "
                f"smollm2-135m."
            ) from exc
        if exc.code == 404:
            raise DownloadError(f"{repo} has no file named {filename!r}") from exc
        raise DownloadError(f"HEAD {url} failed: {exc}") from exc
    except urllib.error.URLError as exc:
        raise DownloadError(f"cannot reach huggingface.co: {exc.reason}") from exc

    resume_from = part.stat().st_size if part.exists() else 0
    if resume_from > expected:
        part.unlink()
        resume_from = 0

    headers = {"User-Agent": "nanoinfer/0.1"}
    if resume_from:
        headers["Range"] = f"bytes={resume_from}-"
    request = urllib.request.Request(url, headers=headers)
    mode = "ab" if resume_from else "wb"

    if not quiet:
        suffix = f" (resuming at {_human(resume_from)})" if resume_from else ""
        print(f"  {filename:24s} {_human(expected)}{suffix}", end="", flush=True)

    with urllib.request.urlopen(request, timeout=120) as response, part.open(mode) as handle:
        downloaded = resume_from
        chunk_size = 1 << 20
        while True:
            block = response.read(chunk_size)
            if not block:
                break
            handle.write(block)
            downloaded += len(block)
            if not quiet and expected:
                pct = 100.0 * downloaded / expected
                sys.stdout.write(f"\r  {filename:24s} {_human(expected)}  {pct:5.1f}%")
                sys.stdout.flush()
    if not quiet:
        print()

    part.replace(target)
    return target


def download_model(
    name_or_repo: str,
    dest: str | Path,
    *,
    force: bool = False,
    quiet: bool = False,
) -> Path:
    """Fetch a complete nanoinfer-loadable checkpoint directory."""
    repo = resolve_repo(name_or_repo)
    out = Path(dest)
    out.mkdir(parents=True, exist_ok=True)
    if not quiet:
        print(f"downloading {repo} -> {out}")
    for filename in CHECKPOINT_FILES:
        try:
            download_file(repo, filename, out, force=force, quiet=quiet)
        except DownloadError:
            if filename == "model.safetensors":
                raise
            raise
    if not quiet:
        total = sum(p.stat().st_size for p in out.glob("*") if p.is_file())
        print(f"done: {_human(total)} in {out}")
    return out


def model_dir_for(alias: str, root: str | Path = "models") -> Path:
    """Default on-disk location for an alias, matching ``nanoinfer download``."""
    return Path(root) / alias


def is_available(model_dir: str | Path) -> bool:
    path = Path(model_dir)
    return (path / "config.json").exists() and (
        (path / "model.safetensors").exists()
        or (path / "model.safetensors.index.json").exists()
    )


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Download a nanoinfer checkpoint")
    parser.add_argument("model", help="alias (smollm2-135m) or repo id (org/name)")
    parser.add_argument("--out", default="models", help="parent directory for checkpoints")
    parser.add_argument("--force", action="store_true", help="re-download even if present")
    args = parser.parse_args(argv)
    dest = model_dir_for(args.model if "/" not in args.model else args.model.split("/")[-1], args.out)
    try:
        download_model(args.model, dest, force=args.force)
    except DownloadError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"\nserve it with:\n  nanoinfer serve --model-dir {dest}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    raise SystemExit(main())
