# ============================================================
# Dockerfile
# Purpose: Build a container image that runs our FastAPI service,
#          so it can be deployed identically anywhere (including GCP).
# ============================================================

# Start from an official Python base image.
# "slim" is a smaller version with fewer unnecessary OS packages —
# keeps our final image size down.
FROM python:3.11-slim

# Set the working directory inside the container.
# All following commands run relative to this folder.
WORKDIR /app

# Copy ONLY requirements.txt first (not all our code yet).
# This is a deliberate ordering trick: Docker caches each step,
# so if our code changes but requirements.txt doesn't, Docker
# skips re-installing dependencies and reuses the cached layer —
# much faster rebuilds during development.
COPY requirements.txt .

# Install dependencies inside the container
RUN pip install --no-cache-dir torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -r requirements.txt

# Now copy the rest of our actual project code
COPY src/ ./src/

# Tell Docker this container listens on port 8000
# (informational — doesn't actually open the port by itself)
EXPOSE 8000

# The command that runs when the container starts.
# Note: host="0.0.0.0" (not 127.0.0.1) is required — it means
# "accept connections from outside the container", not just
# from localhost inside it.
CMD ["uvicorn", "src.inference:app", "--host", "0.0.0.0", "--port", "8000"]