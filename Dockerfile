FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app
COPY requirements.txt ./
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY brewinsight ./brewinsight
COPY sql ./sql
COPY tests ./tests
COPY app.py ./
RUN mkdir -p /app/artifacts
EXPOSE 8501
# The pipeline is deliberately a separate, explicit command.
CMD ["python", "-m", "streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.headless=true", "--browser.gatherUsageStats=false"]
