FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .

# CPU-only PyTorch first (much smaller than the default CUDA build),
# then everything else. torch is not listed in requirements.txt on purpose.
RUN pip install --no-cache-dir torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/

# The page library (images + SQLite) is stored here. Mount a volume on /data
# so uploaded pages survive container restarts.
ENV DOCUMIND_STORAGE=/data
ENV DOCUMIND_MODEL_CACHE=/data/models

EXPOSE 8000

CMD ["uvicorn", "inference:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]