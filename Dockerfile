FROM python:3.11-slim

WORKDIR /service

# Install dependencies first so the layer is cached across code changes.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ ./app/
COPY monitoring/ ./monitoring/

EXPOSE 8000

# Default to the dependency-free template backend; override at run time, e.g.
#   docker run -e TROUBLESHOOTER_LLM_BACKEND=anthropic -e ANTHROPIC_API_KEY=... ...
ENV TROUBLESHOOTER_LLM_BACKEND=template

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
