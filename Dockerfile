FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
COPY requirements-api.txt .
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir -r requirements-api.txt
COPY api api
COPY src src
COPY configs configs
COPY models models
COPY results/metrics.json results/metrics.json
EXPOSE 8000
CMD ["sh","-c","exec uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
