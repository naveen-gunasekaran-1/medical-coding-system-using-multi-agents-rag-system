FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt /app/
RUN pip install --no-cache-dir --default-timeout=1000 --retries 3 -r requirements.txt
COPY . /app
ENV PYTHONUNBUFFERED=1
EXPOSE 8000
CMD ["uvicorn", "medical_coding_service.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
