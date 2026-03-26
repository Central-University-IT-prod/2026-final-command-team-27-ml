# ML inference server (build from ml/ directory: docker build -t ml-inference .)
# Or from repo root: docker build -f ml/Dockerfile -t ml-inference ml/

FROM python:3.11-slim

WORKDIR /app

COPY server/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY __init__.py /app/ml/__init__.py
COPY server /app/ml/server

ENV ARTIFACTS_DIR=/app/artifacts
EXPOSE 8000

CMD ["python", "-m", "uvicorn", "ml.server.main:app", "--host", "0.0.0.0", "--port", "8000"]
