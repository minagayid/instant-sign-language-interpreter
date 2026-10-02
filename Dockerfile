FROM python:3.11-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY signlang ./signlang
RUN pip install --no-cache-dir .
COPY artifacts ./artifacts
EXPOSE 8000
CMD ["uvicorn", "signlang.api:app", "--host", "0.0.0.0", "--port", "8000"]
