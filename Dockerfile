FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt ./requirements.txt
COPY web/requirements.txt ./web/requirements.txt
RUN pip install --no-cache-dir -r web/requirements.txt
COPY run_experiment.py ./
COPY results ./results
COPY web ./web
RUN useradd --create-home appuser && mkdir -p /app/instance && chown -R appuser:appuser /app
USER appuser
EXPOSE 8000
CMD ["gunicorn", "--bind", "0.0.0.0:8000", "--workers", "1", "--threads", "4", "web.app:create_app()"]
