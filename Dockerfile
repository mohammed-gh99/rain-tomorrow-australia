FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# System dependency required by XGBoost
RUN apt-get update && \
    apt-get install -y --no-install-recommends libgomp1 && \
    rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .

RUN python -m pip install --no-cache-dir --upgrade pip && \
    python -m pip install --no-cache-dir -r requirements.txt

# Copy inference application
COPY predict.py .

# Copy required model artifacts
COPY models/model.bin models/
COPY models/preprocessor.joblib models/
COPY models/model.onnx models/

ENTRYPOINT ["python", "predict.py"]
