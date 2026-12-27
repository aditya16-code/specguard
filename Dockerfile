FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Download the retrieval models into the image so startup is fast
RUN python -c "from sentence_transformers import CrossEncoder, SentenceTransformer; SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2'); CrossEncoder('cross-encoder/mmarco-mMiniLMv2-L12-H384-v1')"

COPY app ./app
COPY main.py .
COPY sample_data ./sample_data
COPY golden_dataset.json .

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
