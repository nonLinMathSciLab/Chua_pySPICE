FROM python:3.12-bookworm

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

RUN apt-get update \
    && apt-get install -y \
        build-essential \
        ca-certificates \
        curl \
        ffmpeg \
        git \
        gnupg \
        graphviz \
        libgl1 \
        libglib2.0-0 \
        libngspice0 \
        libngspice0-dev \
        ngspice \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspaces/analog_sync

COPY .devcontainer/requirements-dev.txt /tmp/requirements-dev.txt
RUN python -m pip install --upgrade pip \
    && python -m pip install --no-cache-dir -r /tmp/requirements-dev.txt

RUN mkdir -p /etc/apt/keyrings \
    && curl -fsSL https://deb.nodesource.com/gpgkey/nodesource-repo.gpg.key \
        | gpg --dearmor -o /etc/apt/keyrings/nodesource.gpg \
    && echo "deb [signed-by=/etc/apt/keyrings/nodesource.gpg] https://deb.nodesource.com/node_22.x nodistro main" \
        > /etc/apt/sources.list.d/nodesource.list \
    && apt-get update \
    && apt-get install -y nodejs \
    && npm install -g @openai/codex \
    && npm cache clean --force \
    && rm -rf /var/lib/apt/lists/*
