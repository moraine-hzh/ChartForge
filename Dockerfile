FROM python:3.12-slim
WORKDIR /srv/chartforge
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HOST=0.0.0.0 PORT=8765 NUMBA_CACHE_DIR=/tmp/numba
RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 libgomp1 \
    && rm -rf /var/lib/apt/lists/* && useradd --create-home --uid 10001 chartforge
COPY studio/requirements.txt studio/requirements.txt
RUN python -m pip install --no-cache-dir -r studio/requirements.txt
COPY src/chartforge/ src/chartforge/
COPY scripts/pattern_stats.py scripts/two_finger_check.py scripts/
COPY studio/ studio/
COPY web/studio/ web/studio/
USER chartforge
EXPOSE 8765
HEALTHCHECK --interval=30s --timeout=5s --start-period=45s --retries=3 CMD ["python","-c","import http.client,os; c=http.client.HTTPConnection('127.0.0.1',int(os.getenv('PORT',8765)),timeout=3); c.request('GET','/api/health'); assert c.getresponse().status==200"]
CMD ["python","-m","studio"]
