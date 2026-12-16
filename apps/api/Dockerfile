# Production image for SentinAI API
FROM python:3.11-slim

# Install system dependencies (libgomp1 is needed for LightGBM)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy requirements and install
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy all source folders needed for the risk pipeline
COPY apps/api/ apps/api/
COPY agents/ agents/
COPY detection/ detection/
COPY features/ features/
COPY ml/ ml/
COPY policy/ policy/
COPY data/ data/

EXPOSE 8000

ENV PYTHONUNBUFFERED=1

# Run FastAPI backend in production mode (no reload)
CMD ["uvicorn", "apps.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
