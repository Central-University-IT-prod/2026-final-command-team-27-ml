# ML inference server: StateAwareMatcherV1
# Build from repo root: docker build -f ml/Dockerfile.ml -t ml-inference .
# Run: docker run -p 8001:8000 -v $(pwd)/ml/artifacts:/app/artifacts ml-inference

FROM python:3.11-slim

WORKDIR /app

# Install deps
COPY ml/server/requirements.txt /app/ml/server/requirements.txt
RUN pip install --no-cache-dir -r /app/ml/server/requirements.txt

# Copy ML package and server (no notebook, no artifacts). Artifacts mounted at run time.
COPY ml/__init__.py /app/ml/
COPY ml/server /app/ml/server

# Mount artifacts when running: -v $(pwd)/ml/artifacts:/app/artifacts
ENV ARTIFACTS_DIR=/app/artifacts

EXPOSE 8000

# Run from /app so that ml.server.main is importable
WORKDIR /app
CMD ["python", "-m", "uvicorn", "ml.server.main:app", "--host", "0.0.0.0", "--port", "8000"]
