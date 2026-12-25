# Stage 1: Build React (Vite) frontend
FROM node:20-slim AS frontend-builder
WORKDIR /app/frontend
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# Stage 2: FastAPI backend + built frontend
FROM python:3.11-slim
WORKDIR /app

# Install system dependency for LightGBM (libgomp1) and build basics
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY backend/requirements.txt ./backend/
RUN pip install --no-cache-dir -r backend/requirements.txt && \
    pip install --no-cache-dir pyarrow huggingface_hub

# Copy backend code, data, models, and repro script
COPY backend/ ./backend/
COPY reproduce.py ./reproduce.py

# Copy built frontend into /app/frontend_dist
COPY --from=frontend-builder /app/frontend/dist ./frontend_dist

# Hugging Face Spaces requires port 7860
EXPOSE 7860
ENV PORT=7860
ENV SPEND_IT_RIGHT_DB=data/spend_it_right_youniverse.db

# On first boot, auto-generate DB/model if missing; otherwise start immediately
WORKDIR /app
CMD ["sh", "-c", "if [ ! -f /app/backend/data/spend_it_right_youniverse.db ]; then python /app/reproduce.py; fi && cd /app/backend && uvicorn src.api.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
