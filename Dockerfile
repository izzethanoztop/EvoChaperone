FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    JAVA_HOME=/usr/lib/jvm/java-21-openjdk-amd64

RUN apt-get update && apt-get install -y --no-install-recommends \
    openjdk-21-jre-headless curl ca-certificates && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md LICENSE CITATION.cff ./
COPY src ./src
RUN pip install --no-cache-dir -e ".[app,dev]"

COPY app ./app
COPY examples ./examples
COPY tests ./tests
COPY results ./results
COPY figures ./figures
COPY docs ./docs
COPY scripts/audit_repo_v6.py ./scripts/audit_repo_v6.py
COPY data/manifests ./data/manifests
COPY manuscript/references_strict.json ./manuscript/references_strict.json

# P2Rank is downloaded at image build for reproducibility
RUN curl -L --fail -o /tmp/p2rank.tar.gz \
      https://github.com/rdk/p2rank/releases/download/2.5.1/p2rank_2.5.1.tar.gz \
 && mkdir -p /opt/p2rank && tar -xzf /tmp/p2rank.tar.gz -C /opt/p2rank --strip-components=1 \
 && rm -f /tmp/p2rank.tar.gz

ENV P2RANK_HOME=/opt/p2rank
RUN evochaperone --help && pytest tests -q

EXPOSE 8501
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501"]
