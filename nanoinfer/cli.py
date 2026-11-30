"""Command-line interface.

``nanoinfer serve``    run the OpenAI-compatible HTTP server
``nanoinfer generate`` one-shot chat in the terminal (streaming by default)
``nanoinfer download`` fetch a checkpoint
``nanoinfer info``     inspect a checkpoint and size the KV cache for this machine
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import sys
import time
from pathlib import Path

from .config import EngineConfig, ModelConfig

log = logging.getLogger("nanoinfer")


def _engine_config_from_args(args: argparse.Namespace) -> EngineConfig:
    options: dict[str, object] = {
        "block_size": args.block_size,
        "num_kv_blocks": args.num_kv_blocks,
        "max_num_seqs": args.max_num_seqs,
        "max_num_batched_tokens": args.max_num_batched_tokens,
        "max_model_len": args.max_model_len,
        "prefill_chunk_size": args.prefill_chunk_size,
        "enable_prefix_caching": not args.no_prefix_caching,
        "fuse_mlp": not getattr(args, "no_fuse_mlp", False),
        "enable_chunked_prefill": not args.no_chunked_prefill,
        "seed": args.seed,
        "blas_threads": getattr(args, "blas_threads", None),
    }
    # Only override the measured defaults when the user actually passed a flag.
    for attr, field in (
        ("prefill_blas_threads", "prefill_blas_threads"),
        ("blas_prefill_min_tokens", "blas_prefill_min_tokens"),
        ("max_waiting_requests", "max_waiting_requests"),
        ("overload_retry_after_s", "overload_retry_after_s"),
        ("max_queue_wait_s", "max_queue_wait_s"),
    ):
        value = getattr(args, attr, None)
        if value is not None:
            options[field] = value
    return EngineConfig(**options)  # type: ignore[arg-type]


def _add_engine_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("engine options")
    group.add_argument("--block-size", type=int, default=16, help="tokens per KV block (default 16)")
    group.add_argument(
        "--num-kv-blocks", type=int, default=512, help="KV cache pool size in blocks (default 512)"
    )
    group.add_argument("--max-num-seqs", type=int, default=32, help="max concurrent sequences")
    group.add_argument(
        "--max-num-batched-tokens", type=int, default=2048, help="token budget per forward pass"
    )
    group.add_argument("--max-model-len", type=int, default=4096, help="max prompt+generation length")
    group.add_argument("--prefill-chunk-size", type=int, default=512, help="max prefill tokens per step")
    group.add_argument("--no-prefix-caching", action="store_true", help="disable prefix block sharing")
    group.add_argument(
        "--no-fuse-mlp",
        action="store_true",
        help="load the classic two-matmul gate/up FFN instead of the fused one "
        "(A/B benchmarking; the fused layout is faster and numerically equivalent)",
    )
    group.add_argument("--no-chunked-prefill", action="store_true", help="disable chunked prefill")
    group.add_argument("--dtype", default="float32", choices=["float32", "float16"])
    group.add_argument(
        "--blas-threads",
        type=int,
        default=None,
        help="BLAS threads per matmul during decode (default: auto, capped — small "
        "GEMMs are slower with many threads; see docs/performance.md)",
    )
    group.add_argument(
        "--prefill-blas-threads",
        type=int,
        default=None,
        help="BLAS threads for prefill-sized forward passes (default: auto, up to 8)",
    )
    group.add_argument(
        "--blas-prefill-min-tokens",
        type=int,
        default=None,
        help="new tokens per forward pass at which prefill threads are used (default 128)",
    )
    group.add_argument(
        "--max-waiting-requests",
        type=int,
        default=None,
        help="bounded admission queue; beyond it the server answers 429 (default 64, "
        "0 disables the bound)",
    )
    group.add_argument(
        "--overload-retry-after",
        type=float,
        default=None,
        help="Retry-After seconds returned with 429 responses (default 1.0)",
    )
    group.add_argument(
        "--max-queue-wait-s",
        type=float,
        default=None,
        help="estimated queue wait above which requests are rejected with 429 "
        "(default 30, 0 disables the check)",
    )
    group.add_argument("--seed", type=int, default=None)


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from .api.app import create_app
    from .serving.engine import Engine

    if not Path(args.model_dir).exists():
        print(f"error: model directory not found: {args.model_dir}", file=sys.stderr)
        print("hint: nanoinfer download smollm2-135m", file=sys.stderr)
        return 1

    started = time.perf_counter()
    engine = Engine.from_pretrained(
        args.model_dir,
        _engine_config_from_args(args),
        dtype=args.dtype,
        seed=args.seed,
        verbose=True,
    )
    print(f"model loaded in {time.perf_counter() - started:.2f}s")
    app = create_app(
        engine,
        getattr(engine, "tokenizer", None),
        api_key=args.api_key,
        rate_limit_rps=args.rate_limit_rps,
        rate_limit_burst=args.rate_limit_burst,
    )
    print(f"serving on http://{args.host}:{args.port}  (OpenAI-compatible at /v1/chat/completions)")
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    from .serving.engine import Engine
    from .serving.sampler import SamplingParams

    engine = Engine.from_pretrained(
        args.model_dir, _engine_config_from_args(args), dtype=args.dtype, verbose=False
    )
    tokenizer = engine.tokenizer  # type: ignore[attr-defined]

    if args.chat:
        messages = [{"role": "user", "content": args.prompt}]
        try:
            prompt_text = tokenizer.apply_chat_template(messages, add_generation_prompt=True)
        except Exception:
            prompt_text = tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, use_builtin_chatml=True
            )
    else:
        prompt_text = args.prompt

    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    params = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        repetition_penalty=args.repetition_penalty,
        max_tokens=args.max_tokens,
        seed=args.seed,
    )
    engine.start()
    started = time.perf_counter()
    first = None
    n_tokens = 0
    pieces: list[str] = []
    try:
        for token_id in engine.generate(prompt_ids, params):
            n_tokens += 1
            if first is None:
                first = time.perf_counter() - started
            piece = tokenizer.decode([token_id], skip_special_tokens=True)
            if args.stream:
                sys.stdout.write(piece)
                sys.stdout.flush()
            else:
                pieces.append(piece)
    finally:
        engine.stop()
    elapsed = time.perf_counter() - started
    if args.stream:
        sys.stdout.write("\n")
    else:
        print("".join(pieces))
    print(
        f"\n--- {n_tokens} tokens in {elapsed:.2f}s "
        f"({n_tokens / elapsed if elapsed else 0:.1f} tok/s, ttft {1000 * (first or 0):.0f} ms) ---",
        file=sys.stderr,
    )
    return 0


def cmd_download(args: argparse.Namespace) -> int:
    from .download import DownloadError, download_model

    alias = args.model
    dest = Path(args.out) / (alias.split("/")[-1] if "/" in alias else alias)
    try:
        download_model(alias, dest, force=args.force)
    except DownloadError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"\nnext:\n  nanoinfer serve --model-dir {dest}")
    return 0


def cmd_info(args: argparse.Namespace) -> int:
    from .cache.kv_cache import KVCache

    config = ModelConfig.from_json(args.model_dir)
    print(json.dumps(config.to_dict(), indent=2))
    print()
    print(f"parameters (config) : {config.num_params_nominal / 1e6:.1f}M")
    print(f"layers/heads/kv     : {config.num_hidden_layers}/{config.num_attention_heads}/{config.num_key_value_heads}"
          f"  (GQA ratio {config.num_query_groups}:1, head_dim {config.resolved_head_dim})")
    print(f"vocab/context       : {config.vocab_size} / {config.max_position_embeddings}")

    # KV sizing: the number a serving engineer actually needs before launching.
    engine_config = EngineConfig(num_kv_blocks=args.num_kv_blocks, block_size=args.block_size)
    cache = KVCache.from_config(
        engine_config,
        num_kv_heads=config.num_key_value_heads,
        head_dim=config.resolved_head_dim,
        num_layers=config.num_hidden_layers,
    )
    per_block = cache.nbytes_per_block
    print()
    print(f"weights (fp32, calc) : {config.num_params_nominal * 4 / 2**20:.0f} MiB")
    print(f"KV per token        : {per_block / cache.block_size / 1024:.1f} KiB")
    print(f"KV per block ({args.block_size:>2d} tok): {per_block / 2**20:.2f} MiB")
    print(f"KV pool             : {cache.num_blocks} blocks = {cache.nbytes / 2**20:.0f} MiB "
          f"({cache.capacity_tokens} tokens of total sequence length)")
    print(f"\nsuggested for 16 GiB RAM: --num-kv-blocks {min(2048, max(128, int((4 * 2**30) // per_block)))}"
          f"  (~4 GiB of KV cache)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nanoinfer",
        description="From-scratch LLM inference server (pure NumPy engine, OpenAI-compatible API)",
    )
    parser.add_argument("--verbose", "-v", action="store_true", help="debug logging")
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="run the HTTP server")
    serve.add_argument("--model-dir", required=True)
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--api-key", default=None, help="require this bearer token")
    serve.add_argument(
        "--rate-limit-rps",
        type=float,
        default=None,
        help="per-client requests/second (in-memory, IP keyed; default disabled)",
    )
    serve.add_argument(
        "--rate-limit-burst",
        type=int,
        default=None,
        help="per-client token-bucket burst (default: ceil(rate))",
    )
    serve.add_argument("--log-level", default="info")
    _add_engine_args(serve)
    serve.set_defaults(func=cmd_serve)

    generate = sub.add_parser("generate", help="generate text from the terminal")
    generate.add_argument("--model-dir", required=True)
    generate.add_argument("--prompt", required=True)
    generate.add_argument("--max-tokens", type=int, default=128)
    generate.add_argument("--temperature", type=float, default=0.7)
    generate.add_argument("--top-p", type=float, default=1.0)
    generate.add_argument("--top-k", type=int, default=-1)
    generate.add_argument("--repetition_penalty", type=float, default=1.1)
    generate.add_argument("--no-chat", dest="chat", action="store_false", help="raw completion, no chat template")
    generate.add_argument("--no-stream", dest="stream", action="store_false")
    _add_engine_args(generate)
    generate.set_defaults(func=cmd_generate)

    download = sub.add_parser("download", help="download a checkpoint")
    download.add_argument("model", help="alias (smollm2-135m, qwen2.5-0.5b) or repo id")
    download.add_argument("--out", default="models")
    download.add_argument("--force", action="store_true")
    download.set_defaults(func=cmd_download)

    info = sub.add_parser("info", help="inspect a checkpoint and size the KV cache")
    info.add_argument("--model-dir", required=True)
    info.add_argument("--block-size", type=int, default=16)
    info.add_argument("--num-kv-blocks", type=int, default=512)
    info.set_defaults(func=cmd_info)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    # Model output is arbitrary Unicode; the Windows console defaults to a legacy
    # code page (cp1252) and would raise UnicodeEncodeError mid-stream.
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            with contextlib.suppress(ValueError, OSError):  # redirected stream
                reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
