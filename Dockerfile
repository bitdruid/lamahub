FROM python:3.14-slim

# git: pip-installs the druidforms framework from its git pin
# libgomp1: the one runtime lib the prebuilt llama.cpp engines need beyond the base image
RUN apt-get update && apt-get install -y --no-install-recommends git libgomp1 && rm -rf /var/lib/apt/lists/*

COPY lamahub /app/lamahub
COPY pyproject.toml /app/pyproject.toml
COPY requirements.txt /app/requirements.txt

# a framework release moves this ref; Docker re-checks a remote ADD on every build, so the
# install below re-runs exactly when the framework changed (unpinned dependency)
ADD https://api.github.com/repos/creepytree/druidforms/git/refs/heads/main /tmp/druidforms.ref

RUN pip install /app

WORKDIR /app

# gguf models of the local engine: mount a volume here
ENV MODELS_DIR=/models

CMD [ "uvicorn", "lamahub.app:app", "--host", "0.0.0.0", "--port", "5000" ]
