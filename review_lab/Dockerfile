FROM python:3.12-slim
WORKDIR /app
COPY review_lab/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt && mkdir /state && chown 10001:10001 /state
COPY src/doceval/ /app/src/doceval/
COPY data/spanish_docs_synthetic.jsonl /app/data/
COPY results/records.jsonl /app/results/
COPY review_lab/index.html /app/review_lab/
ENV PYTHONPATH=/app/src LAB_DATA=/state PYTHONDONTWRITEBYTECODE=1
USER 10001:10001
EXPOSE 8000
CMD ["uvicorn", "doceval.service:app", "--host", "0.0.0.0", "--port", "8000"]
