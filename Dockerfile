# Prescription Reader, full image (PyTorch + EasyOCR) with the public-demo settings. Runs as a
# Hugging Face Docker Space (port 7860, user id 1000). The free public demo uses the slim
# Dockerfile.public instead (see render.yaml).
#   docker build -t rxparse .
#   docker run -p 7860:7860 -e GEMINI_API_KEY=... rxparse   # then open http://localhost:7860
# Without GEMINI_API_KEY the app falls back to EasyOCR + rules and the query bot is unavailable.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN apt-get update \
 && apt-get install -y --no-install-recommends libglib2.0-0 libgl1 \
 && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 user
WORKDIR /app

COPY requirements.txt requirements-ml.txt requirements-serve.txt ./
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements-ml.txt -r requirements-serve.txt

USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH
# Download EasyOCR weights at build time so the container starts without network access.
RUN python -c "import easyocr; easyocr.Reader(['en'], gpu=False, verbose=False)"

COPY --chown=user . .
# Build the synthetic prescription store (20 invented patients, 60 prescriptions). It is not in
# git; the fast text mode parses the generated prescriptions without rendering or OCR.
RUN python -m scripts.seed_db --source text --engine easyocr --extractor rules

# Public demo settings (see configs/default.yaml for what each one does).
ENV RXPARSE_OCR__ENGINE=gemini \
    RXPARSE_NER__EXTRACTOR=llm \
    RXPARSE_STORE__ALLOW_WRITES=true \
    RXPARSE_STORE__MAX_PATIENTS=150 \
    RXPARSE_STORE__MAX_PRESCRIPTIONS=300 \
    RXPARSE_STORE__RESET_EVERY_HOURS=24 \
    RXPARSE_LIMITS__TRUSTED_PROXY_HOPS=1 \
    RXPARSE_LIMITS__EXTRACT_PER_HOUR=15 \
    RXPARSE_LIMITS__ASK_PER_HOUR=30 \
    RXPARSE_LIMITS__SAVE_PER_HOUR=5 \
    RXPARSE_LIMITS__GEMINI_DAILY_CAP=300
EXPOSE 7860
# One worker: the rate limits and the daily cap are kept in memory.
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1"]
