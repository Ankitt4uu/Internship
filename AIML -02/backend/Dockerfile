FROM python:3.11-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir --upgrade pip

# 1) CPU-only PyTorch on its own layer (cached after the first success)
RUN pip install --no-cache-dir --retries 10 --default-timeout 120 \
    torch --index-url https://download.pytorch.org/whl/cpu

# 2) Everything else
COPY requirements-backend.txt .
RUN pip install --no-cache-dir --retries 10 --default-timeout 120 -r requirements-backend.txt

COPY ml ./ml
COPY backend ./backend
COPY models ./models
ENV PYTHONPATH=/app
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]