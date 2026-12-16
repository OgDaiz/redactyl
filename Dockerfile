FROM python:3.11-slim

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir .

# Mount or copy a trained model here, e.g. -v ./models/redactyl-ner/onnx:/model
ENV REDACTYL_HOST=0.0.0.0 \
    REDACTYL_PORT=8787
EXPOSE 8787
USER nobody
ENTRYPOINT ["redactyl", "serve"]
