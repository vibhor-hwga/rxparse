# RxParse API + demo. Works as a Hugging Face Docker Space (port 7860, user id 1000).
#   docker build -t rxparse .
#   docker run -p 7860:7860 rxparse          # then open http://localhost:7860
#   docker run -p 7860:7860 -e RXPARSE_OCR__ENGINE=trocr rxparse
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
# Public demo: visitors can read the prescription store but not write to it.
ENV RXPARSE_STORE__ALLOW_WRITES=false
EXPOSE 7860
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "7860"]
