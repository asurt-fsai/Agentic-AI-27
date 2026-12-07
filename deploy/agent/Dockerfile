FROM python:3.13-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY deploy/agent/healthcheck.py /app/healthcheck.py
RUN pip install --no-cache-dir .
CMD ["sleep", "infinity"]