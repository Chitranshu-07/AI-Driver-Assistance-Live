FROM python:3.12-slim

# OpenCV (mediapipe ke saath aata hai) ko ye system libraries chahiye
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 libegl1 libgles2 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements-deploy.txt .
RUN pip install --no-cache-dir -r requirements-deploy.txt

COPY . .

# Awaaz ki mp3 files (agar pehle se nahi hain to yahin ban jaati hain)
RUN python audio.py || true

ENV HOST=0.0.0.0 \
    PORT=7860 \
    DATA_DIR=/data \
    PYTHONUNBUFFERED=1
RUN mkdir -p /data

EXPOSE 7860

# 1 worker + kai threads: har user ki state memory mein rehti hai, isliye worker ek hi.
CMD gunicorn app:app --bind 0.0.0.0:${PORT} --workers 1 --threads 4 --timeout 120