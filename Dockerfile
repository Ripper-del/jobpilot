FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY jobpilot ./jobpilot
RUN pip install --no-cache-dir .
COPY feeds.yaml facts.example.md ./

EXPOSE 8000
CMD ["uvicorn", "jobpilot.api:app", "--host", "0.0.0.0", "--port", "8000"]
