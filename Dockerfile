FROM python:3.11-slim
WORKDIR /app
COPY rounding_relay /app/rounding_relay
COPY tests /app/tests
COPY cases /app/cases
COPY requirements.txt /app/requirements.txt
ENV PYTHONDONTWRITEBYTECODE=1
ENTRYPOINT ["python", "-B", "-m", "rounding_relay"]
CMD ["--help"]
