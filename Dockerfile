# Container image for a hosted dashboard (docs/deployment.md).
#
# The image holds the app only: the cache and correlation store come from a
# snapshot zip made by `faostat-corr pack-snapshot`. Pass its URL at build
# time to bake the data into the image, or at run time to fetch it on first
# start (into the /data volume, if you mount one):
#
#   docker build -t faostat-corr \
#     --build-arg FAOSTAT_CORR_DATA_URL=https://.../faostat-data.zip \
#     --build-arg FAOSTAT_CORR_DATA_SHA256=<sha256> .
#   docker run -p 8501:8501 faostat-corr
#
# No FAOSTAT credentials are needed: the dashboard only reads local files.

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    FAOSTAT_CORR_DATA_DIR=/data \
    PORT=8501

# Run as an unprivileged user (uid 1000, as Hugging Face Spaces expect).
RUN useradd --create-home --uid 1000 app

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY .streamlit/config.toml ./.streamlit/config.toml
RUN pip install .

ARG FAOSTAT_CORR_DATA_URL=""
ARG FAOSTAT_CORR_DATA_SHA256=""
RUN mkdir -p /data \
    && if [ -n "$FAOSTAT_CORR_DATA_URL" ]; then \
         faostat-corr fetch-snapshot --url "$FAOSTAT_CORR_DATA_URL" \
           ${FAOSTAT_CORR_DATA_SHA256:+--sha256 "$FAOSTAT_CORR_DATA_SHA256"}; \
       fi \
    && chown -R app:app /data /app

USER app
EXPOSE 8501

CMD ["sh", "-c", "exec streamlit run src/faostat_corr/app/Home.py --server.address=0.0.0.0 --server.port=${PORT} --server.headless=true --browser.gatherUsageStats=false"]
