# The Python side of the pipeline, so it runs the same on any machine with Docker.
# Used by the "app" service in docker-compose.yml, next to the Postgres service.
FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore \
    HF_HOME=/cache/huggingface

# A non-root user, with a cache directory it owns, so the named volume mounted
# there for the downloaded models inherits that ownership.
RUN useradd --create-home --uid 1000 app \
    && mkdir -p /cache/huggingface /app \
    && chown -R app:app /cache /app
WORKDIR /app

# CPU-only torch first: on Linux x86_64 the default PyPI wheel pulls in several
# GB of CUDA libraries that the pipeline never uses.
# torchvision comes from the same index, because PyPI's Linux torchvision is
# built against the CUDA torch and fails on the CPU one with
# "operator torchvision::nms does not exist" when Docling loads its layout model.
# The versions are the ones requirements.txt resolves to.
RUN pip install --index-url https://download.pytorch.org/whl/cpu \
    torch==2.15.0 torchvision==0.29.2

# Dependencies before the source, so a code change does not reinstall them.
# The last line of requirements.txt, "-e .", needs the source and runs below.
COPY requirements.txt ./
RUN grep -v '^-e ' requirements.txt > /tmp/requirements-deps.txt \
    && pip install -r /tmp/requirements-deps.txt

COPY --chown=app:app . .
RUN pip install --no-deps -e .

USER app
CMD ["python", "query.py", "--help"]
