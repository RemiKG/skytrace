FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY requirements-api.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.8.0 && pip install --no-cache-dir -r requirements-api.txt
COPY api.py network_layout.py sky_model.py features.py discussions.py text_encoder.py offices.csv stations.csv ./
COPY artifacts/ ./artifacts/
COPY examples/ ./examples/
COPY docs/data/ ./docs/data/
RUN useradd --create-home appuser && mkdir -p /app/.cache && chown appuser /app/.cache
USER appuser
EXPOSE 8080
CMD ["uvicorn","api:app","--host","0.0.0.0","--port","8080"]

