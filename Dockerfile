FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 KALSHI_LIVE_TRADING_ENABLED=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/* && useradd -m -u 10001 paper
WORKDIR /app
COPY requirements.txt .
COPY src/ src/
COPY dashboard/ dashboard/
COPY team.json team_app.py config.yaml cloud.py ./
RUN mkdir data logs models && chown paper:paper data logs
RUN --mount=type=secret,id=ca,target=/etc/ssl/certs/ca-certificates.crt sed "s/^xgboost==/xgboost-cpu==/" requirements.txt > /tmp/cpu.txt && pip install --no-compile --no-cache-dir -r /tmp/cpu.txt && chmod -R a+rX /app && runuser -u paper -- python -m unittest src.test_concurrent src.test_team_eth
USER paper
ENTRYPOINT ["python","cloud.py"]
CMD ["worker"]
