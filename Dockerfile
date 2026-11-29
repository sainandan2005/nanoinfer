# nanoinfer runtime image.
#
# Weights are NOT baked in (hundreds of MB, and model licenses are not ours to
# redistribute). Mount or download a checkpoint at run time:
#
#   docker build -t nanoinfer .
#   docker run --rm -p 8000:8000 -v "$PWD/models:/models" nanoinfer
#   curl localhost:8000/healthz
#
# To bake a checkpoint in instead, add `RUN python -m nanoinfer.cli download ...`.

FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    NANOINFER_MODEL_DIR=/models/smollm2-135m

WORKDIR /app

# Dependency layer first so code edits do not invalidate it.
COPY pyproject.toml README.md ./
COPY nanoinfer ./nanoinfer
RUN pip install --no-cache-dir .

COPY bench ./bench
COPY docs ./docs
COPY tests ./tests

# Non-root user: the server only reads weights and writes nothing.
RUN useradd --create-home --shell /usr/sbin/nologin nanoinfer \
    && chown -R nanoinfer:nanoinfer /app
USER nanoinfer

EXPOSE 8000

# /healthz is cheap and does not touch the scheduler, so it is safe to poll.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=4).status == 200 else 1)"

ENTRYPOINT ["nanoinfer", "serve", "--host", "0.0.0.0", "--port", "8000"]
CMD ["--model-dir", "/models/smollm2-135m"]
