"""FastAPI application exposing an OpenAI-compatible inference API.

The point of matching OpenAI's wire format is leverage: the official ``openai``
client, LangChain, LlamaIndex, Open WebUI and a hundred other tools can talk to
this server with only a ``base_url`` change. It also forces the API to be honest
about the things that matter in production — streaming, cancellation, usage
accounting, and error shapes.

Two details that are easy to get wrong and are handled explicitly here:

**Cancellation.** When a client disconnects mid-stream, ASGI raises
``CancelledError`` inside the generator. We abort the request in the engine so its
KV blocks are freed *immediately*. Without this, abandoned requests keep consuming
cache until they hit their token limit, and a noisy client can starve the server.

**Stop strings.** ``stop=["\\n\\n"]`` cannot be enforced by the engine, because it
operates on token ids and a stop string may span token boundaries. So the engine
also gets the *single-token* encodings of the stop strings (cheap early exit), and
the API layer runs a hold-back buffer that withholds the last ``len(stop) - 1``
characters of the stream so a partial match is never emitted.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi import Request as HttpRequest
from fastapi.responses import JSONResponse, Response, StreamingResponse

from ..serving.engine import Engine, EngineError, EngineOverloaded
from ..serving.request import ErrorEvent, FinishEvent, OutputEvent, TokenEvent
from ..serving.sampler import SamplingParams
from ..tokenizer import IncrementalDetokenizer, TemplateError
from .schemas import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    CompletionChoice,
    CompletionRequest,
    CompletionResponse,
    CompletionTextChoice,
    DeltaMessage,
    ErrorBody,
    ErrorResponse,
    ModelCard,
    ModelList,
    Usage,
    new_completion_id,
    now_ts,
)

logger = logging.getLogger(__name__)

_SSE_DONE = "data: [DONE]\n\n"


class StopStringBuffer:
    """Hold back enough characters that a stop string can never leak through.

    If the stop strings are ``["\\n\\n", "<|end|>"]`` then a partial match needs at
    most ``max(len) - 1 == 8`` characters of lookahead, so we emit everything
    except the trailing 8 characters until either a stop is found or the stream
    ends.
    """

    def __init__(self, stops: tuple[str, ...]) -> None:
        self.stops = tuple(s for s in stops if s)
        self._holdback = max((len(s) - 1 for s in self.stops), default=0)
        self._pending = ""
        self.stopped = False

    def push(self, text: str) -> str:
        """Feed decoded text; return the part that is safe to emit."""
        if not text or self.stopped:
            return ""
        self._pending += text
        earliest = -1
        for stop in self.stops:
            index = self._pending.find(stop)
            if index != -1 and (earliest == -1 or index < earliest):
                earliest = index
        if earliest != -1:
            self.stopped = True
            out = self._pending[:earliest]
            self._pending = ""
            return out
        if self._holdback == 0:
            out, self._pending = self._pending, ""
            return out
        if len(self._pending) <= self._holdback:
            return ""
        out = self._pending[: -self._holdback]
        self._pending = self._pending[-self._holdback :]
        return out

    def flush(self) -> str:
        out, self._pending = self._pending, ""
        return out


def _cut_at_stop(text: str, stops: tuple[str, ...]) -> tuple[str, bool]:
    earliest = -1
    for stop in stops:
        index = text.find(stop)
        if index != -1 and (earliest == -1 or index < earliest):
            earliest = index
    if earliest == -1:
        return text, False
    return text[:earliest], True


def _sampling_params(payload: ChatCompletionRequest | CompletionRequest, tokenizer: Any) -> SamplingParams:
    stops = payload.stop_strings
    # Single-token stop strings can be enforced inside the engine, saving a full
    # decode step of latency. Multi-token stops fall back to text matching.
    stop_token_ids: set[int] = set()
    for stop in stops:
        try:
            ids = tokenizer.encode(stop, add_special_tokens=False)
        except Exception:  # pragma: no cover - defensive
            continue
        if len(ids) == 1:
            stop_token_ids.add(ids[0])
    return SamplingParams(
        temperature=payload.temperature,
        top_p=payload.top_p,
        top_k=payload.top_k,
        min_p=getattr(payload, "min_p", 0.0),
        repetition_penalty=payload.repetition_penalty,
        max_tokens=payload.resolved_max_tokens,
        stop=stops,
        stop_token_ids=frozenset(stop_token_ids),
        seed=payload.seed,
        ignore_eos=getattr(payload, "ignore_eos", False),
    )


def _render_chat_prompt(payload: ChatCompletionRequest, tokenizer: Any) -> str:
    messages = [message.as_template_dict() for message in payload.messages]
    try:
        return tokenizer.apply_chat_template(messages, add_generation_prompt=True)
    except TemplateError:
        # Qwen2.5's shipped template has tool/elif branches we do not render.
        # Its format is plain ChatML, which the built-in renderer produces.
        return tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, use_builtin_chatml=True
        )


def _chunk(
    completion_id: str,
    created: int,
    model: str,
    delta: DeltaMessage,
    finish_reason: str | None = None,
    extra: dict[str, Any] | None = None,
) -> str:
    payload: dict[str, Any] = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": delta.model_dump(exclude_none=True), "finish_reason": finish_reason}],
    }
    if extra:
        payload.update(extra)
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


class _TokenBucket:
    """In-memory per-client token bucket (per process, IP keyed).

    This is a defensive guard for a reference server, not a replacement for a
    gateway: it lives in one process, keys on the client IP (no identity), and
    forgets idle clients only when they come back. Off by default.
    """

    def __init__(self, rate_per_s: float, burst: int) -> None:
        if rate_per_s <= 0:
            raise ValueError("rate_per_s must be positive")
        if burst <= 0:
            raise ValueError("burst must be positive")
        self.rate = float(rate_per_s)
        self.capacity = float(burst)
        self._lock = threading.Lock()
        self._buckets: dict[str, tuple[float, float]] = {}  # key -> (tokens, stamp)

    def take(self, key: str) -> float:
        """Consume one token; return 0.0 if allowed, else seconds until it would be."""
        now = time.monotonic()
        with self._lock:
            tokens, stamp = self._buckets.get(key, (self.capacity, now))
            tokens = min(self.capacity, tokens + (now - stamp) * self.rate)
            if tokens >= 1.0:
                self._buckets[key] = (tokens - 1.0, now)
                return 0.0
            self._buckets[key] = (tokens, now)
            return (1.0 - tokens) / self.rate


def _overloaded_response(exc: EngineOverloaded) -> HTTPException:
    """429 + Retry-After when the admission queue is full (load shedding).

    A capacity-exhausted server should tell the client to back off; answering 500
    or accepting the request into an unbounded queue both hide the overload.
    """
    retry_after = max(1, int(round(float(exc.retry_after))))
    return HTTPException(
        status_code=429,
        detail={"message": str(exc), "type": "server_overloaded"},
        headers={"Retry-After": str(retry_after)},
    )


def create_app(
    engine: Engine,
    tokenizer: Any = None,
    *,
    model_name: str | None = None,
    api_key: str | None = None,
    rate_limit_rps: float | None = None,
    rate_limit_burst: int | None = None,
) -> FastAPI:
    """Build the ASGI app around an engine (already loaded, not necessarily started)."""
    tokenizer = tokenizer if tokenizer is not None else getattr(engine, "tokenizer", None)
    if tokenizer is None:
        raise ValueError("create_app needs a tokenizer (pass one or set engine.tokenizer)")
    model_id = model_name or engine.model_name
    requires_auth = api_key if api_key is not None else os.environ.get("NANOINFER_API_KEY")
    limiter = (
        _TokenBucket(rate_limit_rps, rate_limit_burst or max(1, int(rate_limit_rps or 1)))
        if rate_limit_rps
        else None
    )

    def rate_limit(request: HttpRequest) -> None:
        if limiter is None:
            return
        client = request.client.host if request.client and request.client.host else "unknown"
        wait = limiter.take(client)
        if wait > 0:
            engine.metrics.record_rejection("rate_limited")
            raise HTTPException(
                status_code=429,
                detail={
                    "message": f"rate limit exceeded for {client}; retry in {wait:.1f}s",
                    "type": "rate_limit_error",
                },
                headers={"Retry-After": str(max(1, int(wait + 0.999)))},
            )

    def engine_error_response(exc: EngineError) -> HTTPException:
        """Map an EngineError to the right status code.

        Client-caused failures are 400; a request that was admitted and then lost its
        KV capacity is a retryable 503 (not a 500), because the client did nothing
        wrong and backoff is the correct action.
        """
        if exc.error_type == "invalid_request_error":
            return HTTPException(
                status_code=400,
                detail={"message": str(exc), "type": "invalid_request_error"},
            )
        if exc.error_type == "server_overloaded":
            return HTTPException(
                status_code=503,
                detail={"message": str(exc), "type": "server_overloaded"},
                headers={"Retry-After": str(max(1, int(round(engine.config.overload_retry_after_s))))},
            )
        return HTTPException(
            status_code=500,
            detail={"message": f"inference failed: {exc}", "type": "server_error"},
        )

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        engine.start()
        logger.info("nanoinfer serving %s", model_id)
        try:
            yield
        finally:
            engine.stop()

    app = FastAPI(
        title="nanoinfer",
        version="0.1.0",
        description="A from-scratch LLM inference server (NumPy engine, OpenAI-compatible API)",
        lifespan=lifespan,
    )
    app.state.engine = engine
    app.state.tokenizer = tokenizer

    # -- auth -----------------------------------------------------------------
    def check_auth(authorization: str | None) -> None:
        if not requires_auth:
            return
        expected = f"Bearer {requires_auth}"
        if authorization != expected:
            raise HTTPException(
                status_code=401,
                detail={"message": "invalid api key", "type": "invalid_request_error"},
            )

    @app.exception_handler(HTTPException)
    async def _http_error(_: HttpRequest, exc: HTTPException) -> JSONResponse:
        detail = exc.detail
        body = (
            ErrorBody(**detail) if isinstance(detail, dict) else ErrorBody(message=str(detail))
        )
        return JSONResponse(
            status_code=exc.status_code,
            content=ErrorResponse(error=body).model_dump(),
            # Forward headers so 429 keeps its Retry-After hint.
            headers=getattr(exc, "headers", None),
        )

    # -- discovery ------------------------------------------------------------
    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:
        stats = engine.stats()
        scheduler_errors = int(stats.get("scheduler_errors", 0))
        return {
            # "degraded" means the engine loop caught an exception: it is still
            # serving, but requests may be stalling, so surface it instead of
            # reporting a flat "ok" while a request never finishes.
            "status": "ok" if scheduler_errors == 0 else "degraded",
            "model": model_id,
            "engine_running": engine.is_running,
            "kv_cache_usage": round(engine.allocator.usage, 4),
            "scheduler_errors": scheduler_errors,
        }

    @app.get("/stats")
    async def stats() -> dict[str, Any]:
        return engine.stats()

    @app.get("/metrics")
    async def metrics() -> Response:
        return Response(content=engine.metrics.render(), media_type="text/plain; version=0.0.4")

    @app.get("/v1/models", response_model=ModelList)
    async def list_models(authorization: str | None = Header(default=None)) -> ModelList:
        check_auth(authorization)
        return ModelList(object="list", data=[ModelCard(id=model_id, created=now_ts())])

    # -- chat completions -----------------------------------------------------
    @app.post("/v1/chat/completions")
    async def chat_completions(
        payload: ChatCompletionRequest,
        authorization: str | None = Header(default=None),
        _: None = Depends(rate_limit),
    ) -> Response:
        check_auth(authorization)
        if payload.n > 1:
            raise HTTPException(
                status_code=400,
                detail={
                    "message": "n > 1 is not supported; issue separate requests instead",
                    "type": "invalid_request_error",
                    "param": "n",
                },
            )
        try:
            prompt_text = _render_chat_prompt(payload, tokenizer)
            prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail={"message": f"failed to build prompt: {exc}", "type": "invalid_request_error"},
            ) from exc
        if not prompt_ids:
            raise HTTPException(
                status_code=400,
                detail={"message": "prompt is empty after tokenisation", "type": "invalid_request_error"},
            )

        params = _sampling_params(payload, tokenizer)
        completion_id = new_completion_id()
        created = now_ts()

        if not payload.stream:
            return await _chat_non_streaming(payload, params, prompt_ids, completion_id, created)

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[OutputEvent] = asyncio.Queue()
        try:
            request = engine.add_request(
                prompt_ids,
                params,
                request_id=completion_id,
                sink=lambda event: loop.call_soon_threadsafe(queue.put_nowait, event),
            )
        except EngineOverloaded as exc:
            raise _overloaded_response(exc) from exc
        if request.is_finished and request.error:
            raise HTTPException(
                status_code=400,
                detail={"message": request.error, "type": "invalid_request_error"},
            )

        async def event_stream() -> AsyncIterator[str]:
            detokenizer = IncrementalDetokenizer(tokenizer)
            stop_buffer = StopStringBuffer(params.stop)
            include_usage = bool(getattr(payload, "stream_options", None) and payload.stream_options.get("include_usage"))  # type: ignore[attr-defined]
            try:
                yield _chunk(completion_id, created, model_id, DeltaMessage(role="assistant", content=""))
                while True:
                    event = await queue.get()
                    if isinstance(event, TokenEvent):
                        text = detokenizer.feed([event.token_id])
                        safe = stop_buffer.push(text)
                        if safe:
                            yield _chunk(completion_id, created, model_id, DeltaMessage(content=safe))
                        if stop_buffer.stopped:
                            engine.abort(request.request_id)
                            break
                    elif isinstance(event, FinishEvent):
                        # Flush the detokenizer first: it may still be holding the
                        # tail of a multi-byte character, and dropping it would make
                        # streamed text disagree with non-streamed text.
                        tail = stop_buffer.push(detokenizer.flush())
                        tail += stop_buffer.flush()
                        if tail:
                            yield _chunk(completion_id, created, model_id, DeltaMessage(content=tail))
                        yield _chunk(
                            completion_id,
                            created,
                            model_id,
                            DeltaMessage(),
                            finish_reason=event.finish_reason,
                        )
                        if include_usage:
                            usage = {
                                "prompt_tokens": event.num_prompt_tokens,
                                "completion_tokens": len(event.output_token_ids),
                                "total_tokens": event.num_prompt_tokens + len(event.output_token_ids),
                            }
                            yield f'data: {json.dumps({"id": completion_id, "object": "chat.completion.chunk", "created": created, "model": model_id, "choices": [], "usage": usage})}\n\n'
                        yield _SSE_DONE
                        break
                    elif isinstance(event, ErrorEvent):
                        error = {"error": ErrorBody(message=event.message, type=event.error_type).model_dump()}
                        yield f"data: {json.dumps(error)}\n\n"
                        break
            finally:
                # Client disconnected or finished: make sure the engine is not
                # still holding KV blocks for this request.
                if not request.is_finished:
                    engine.abort(request.request_id)

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    async def _chat_non_streaming(
        payload: ChatCompletionRequest,
        params: SamplingParams,
        prompt_ids: list[int],
        completion_id: str,
        created: int,
    ) -> JSONResponse:
        try:
            tokens, finish_reason, _ttft = await asyncio.to_thread(
                engine.generate_text_result, prompt_ids, params
            )
        except EngineOverloaded as exc:
            raise _overloaded_response(exc) from exc
        except EngineError as exc:
            raise engine_error_response(exc) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail={"message": f"inference failed: {exc}", "type": "server_error"},
            ) from exc
        text = tokenizer.decode(tokens, skip_special_tokens=True)
        text, _ = _cut_at_stop(text, params.stop)
        body = ChatCompletionResponse(
            id=completion_id,
            created=created,
            model=model_id,
            choices=[
                CompletionChoice(
                    index=0,
                    message=DeltaMessage(role="assistant", content=text).model_dump(),  # type: ignore[arg-type]
                    finish_reason=finish_reason.value,
                )
            ],
            usage=Usage(
                prompt_tokens=len(prompt_ids),
                completion_tokens=len(tokens),
                total_tokens=len(prompt_ids) + len(tokens),
            ),
        )
        return JSONResponse(content=body.model_dump())

    # -- text completions -----------------------------------------------------
    @app.post("/v1/completions")
    async def completions(
        payload: CompletionRequest,
        authorization: str | None = Header(default=None),
        _: None = Depends(rate_limit),
    ) -> Response:
        check_auth(authorization)
        if isinstance(payload.prompt, list):
            if len(payload.prompt) != 1:
                raise HTTPException(
                    status_code=400,
                    detail={"message": "batched prompts are not supported", "type": "invalid_request_error"},
                )
            prompt_text = payload.prompt[0]
        else:
            prompt_text = payload.prompt
        prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
        if not prompt_ids:
            raise HTTPException(
                status_code=400,
                detail={"message": "prompt is empty after tokenisation", "type": "invalid_request_error"},
            )
        params = _sampling_params(payload, tokenizer)
        completion_id = new_completion_id()
        created = now_ts()

        if payload.stream:
            loop = asyncio.get_running_loop()
            queue: asyncio.Queue[OutputEvent] = asyncio.Queue()
            try:
                request = engine.add_request(
                    prompt_ids,
                    params,
                    request_id=completion_id,
                    sink=lambda event: loop.call_soon_threadsafe(queue.put_nowait, event),
                )
            except EngineOverloaded as exc:
                raise _overloaded_response(exc) from exc

            async def text_stream() -> AsyncIterator[str]:
                detokenizer = IncrementalDetokenizer(tokenizer)
                stop_buffer = StopStringBuffer(params.stop)
                try:
                    while True:
                        event = await queue.get()
                        if isinstance(event, TokenEvent):
                            safe = stop_buffer.push(detokenizer.feed([event.token_id]))
                            if safe:
                                chunk = {
                                    "id": completion_id,
                                    "object": "text_completion",
                                    "created": created,
                                    "model": model_id,
                                    "choices": [{"index": 0, "text": safe, "finish_reason": None}],
                                }
                                yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                            if stop_buffer.stopped:
                                engine.abort(request.request_id)
                                break
                        elif isinstance(event, FinishEvent):
                            tail = stop_buffer.push(detokenizer.flush())
                            tail += stop_buffer.flush()
                            if tail:
                                chunk = {
                                    "id": completion_id,
                                    "object": "text_completion",
                                    "created": created,
                                    "model": model_id,
                                    "choices": [{"index": 0, "text": tail, "finish_reason": None}],
                                }
                                yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                            chunk = {
                                "id": completion_id,
                                "object": "text_completion",
                                "created": created,
                                "model": model_id,
                                "choices": [{"index": 0, "text": "", "finish_reason": event.finish_reason}],
                            }
                            yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                            yield _SSE_DONE
                            break
                        elif isinstance(event, ErrorEvent):
                            yield f'data: {json.dumps({"error": {"message": event.message}})}\n\n'
                            break
                finally:
                    if not request.is_finished:
                        engine.abort(request.request_id)

            return StreamingResponse(
                text_stream(),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )

        try:
            tokens, finish_reason, _ = await asyncio.to_thread(engine.generate_text_result, prompt_ids, params)
        except EngineOverloaded as exc:
            raise _overloaded_response(exc) from exc
        except EngineError as exc:
            raise engine_error_response(exc) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail={"message": f"inference failed: {exc}", "type": "server_error"},
            ) from exc
        text = tokenizer.decode(tokens, skip_special_tokens=True)
        text, _ = _cut_at_stop(text, params.stop)
        if payload.echo:
            text = prompt_text + text
        body = CompletionResponse(
            id=completion_id,
            created=created,
            model=model_id,
            choices=[CompletionTextChoice(index=0, text=text, finish_reason=finish_reason.value)],
            usage=Usage(
                prompt_tokens=len(prompt_ids),
                completion_tokens=len(tokens),
                total_tokens=len(prompt_ids) + len(tokens),
            ),
        )
        return JSONResponse(content=body.model_dump())

    return app


def build_app_from_model_dir(
    model_dir: str,
    *,
    engine_config: Any = None,
    api_key: str | None = None,
) -> FastAPI:
    """Convenience for ``uvicorn --factory`` style serving."""
    engine = Engine.from_pretrained(model_dir, engine_config, verbose=True)
    return create_app(engine, getattr(engine, "tokenizer", None), api_key=api_key)
