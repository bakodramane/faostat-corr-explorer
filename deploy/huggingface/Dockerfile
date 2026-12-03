# Dockerfile for a Hugging Face Docker Space (docs/deployment.md, option B).
# Copy this file and README.md from deploy/huggingface/ into the Space's own
# repository. It builds the app from a pinned ref of the GitHub repository,
# then fetches the data snapshot named by the Space's variables.
#
# Space settings -> Variables and secrets:
#   variable FAOSTAT_CORR_DATA_URL     the snapshot zip URL
#   variable FAOSTAT_CORR_DATA_SHA256  its checksum (recommended)
#   secret   FAOSTAT_CORR_DATA_TOKEN   only for a private download location
# The app reads them at run time and fetches the snapshot into /data when
# the Space starts (and again after a restart, since Space storage is not
# persistent).

FROM python:3.12-slim

ARG REPO_URL=https://github.com/bakodramane/faostat-corr-explorer.git
# A branch, tag or commit. Pin a tag or commit for a reproducible Space.
ARG REPO_REF=main

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    FAOSTAT_CORR_DATA_DIR=/data \
    PORT=8501

RUN apt-get update \
    && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 app

WORKDIR /app
RUN git clone "$REPO_URL" . \
    && git checkout "$REPO_REF" \
    && rm -rf .git \
    && pip install . \
    && mkdir -p /data \
    && chown -R app:app /data /app

USER app
EXPOSE 8501

CMD ["sh", "-c", "exec streamlit run src/faostat_corr/app/Home.py --server.address=0.0.0.0 --server.port=${PORT} --server.headless=true --browser.gatherUsageStats=false"]
