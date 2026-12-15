FROM python:3.13-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements-web.txt .
RUN pip install --no-cache-dir -r requirements-web.txt

COPY app_velov.py live_service.py index.html ./
COPY static ./static
COPY web_cache/modeles.joblib \
     web_cache/live_profiles.parquet \
     web_cache/live_station_stats.parquet \
     web_cache/stations_enriched.parquet \
     web_cache/stations_meta.json \
     ./web_cache/

ENV PYTHONUNBUFFERED=1
CMD ["python", "app_velov.py", "--host", "0.0.0.0"]
