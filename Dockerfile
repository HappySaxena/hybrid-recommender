FROM node:24-bookworm-slim AS web
WORKDIR /web
COPY frontend/package*.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
ENV VITE_API_URL=/api
RUN npm run build

FROM python:3.11-slim AS runtime
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    PORT=10000 API_DATABASE=/tmp/aura/sessions.sqlite3 API_ORIGINS="" AURA_BUNDLE=/run/aura/bundle.zip
COPY requirements-inference.txt ./
RUN pip install --only-binary=:all: --no-cache-dir -r requirements-inference.txt \
    && useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin aura
COPY backend/ backend/
COPY src/recommender/ src/recommender/
COPY --from=web /web/dist/ static/
USER 10001
EXPOSE 10000
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
  CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:'+os.environ['PORT']+'/health',timeout=3)"
CMD ["python", "-m", "backend.production"]
