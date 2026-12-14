FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

COPY requirements.txt .
RUN pip install -r requirements.txt

# Code, prompts, evals and the committed anonymized corpus. Models are not baked in (~1.5 GB):
# they download into the .cache volume on the first start and stay there.
COPY . .

EXPOSE 8000
# One worker on purpose: the toolbox (one MCP subprocess) and the embedder live in this process.
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
