FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

COPY src ./src
COPY pyproject.toml README.md ./
RUN pip install --no-cache-dir .
COPY app.py ./
COPY data ./data

RUN mkdir -p /app/artifacts
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
