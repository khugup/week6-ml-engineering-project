FROM python:3.11

WORKDIR /app

COPY . .

RUN pip install -r deployment/requirements.txt

CMD ["uvicorn", "deployment.api:app", "--host", "0.0.0.0", "--port", "8000"]