# Stage 1: Build React (Vite) frontend
FROM node:20-slim AS frontend-builder
WORKDIR /app/frontend
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# Stage 2: FastAPI backend + built frontend (lean for Render Free tier 512 MB RAM & HF Spaces)
FROM python:3.11-slim
WORKDIR /app

# OpenMP runtime used by scikit-learn HistGradientBoostingRegressor
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

# Install lean Python dependencies (no prophet / lightgbm / langchain bloat)
COPY backend/requirements.txt ./backend/
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r backend/requirements.txt

# Copy backend code, data, models, and repro script
COPY backend/ ./backend/
COPY reproduce.py ./reproduce.py

# Download prebuilt YouNiverse DB (data-v1, 85.7 MB) and prebuilt v2 models (data-v2, 4.4 MB total)
# Zero training at build time or container boot — deploys in ~90s and fits 512 MB RAM easily.
RUN mkdir -p /app/backend/data /app/backend/models && \
    python -c "import urllib.request; \
urllib.request.urlretrieve('https://github.com/isumitjatav/spend-it-right/releases/download/data-v1/spend_it_right_youniverse.db', '/app/backend/data/spend_it_right_youniverse.db'); \
urllib.request.urlretrieve('https://github.com/isumitjatav/spend-it-right/releases/download/data-v2/influencer_intel.pkl', '/app/backend/models/influencer_intel.pkl'); \
urllib.request.urlretrieve('https://github.com/isumitjatav/spend-it-right/releases/download/data-v2/trend_scout.pkl', '/app/backend/models/trend_scout.pkl')"

# Copy built frontend into /app/frontend_dist
COPY --from=frontend-builder /app/frontend/dist ./frontend_dist

EXPOSE 7860
ENV PORT=7860
ENV SPEND_IT_RIGHT_DB=data/spend_it_right_youniverse.db

WORKDIR /app/backend
CMD ["sh", "-c", "uvicorn src.api.main:app --host 0.0.0.0 --port ${PORT:-7860} --workers 1"]
