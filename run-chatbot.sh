#!/bin/bash
#
# RAG Chatbot Docker runner.
#
# Note: this script no longer prints admin credentials. The previous version
# echoed "password 'admin123'" to the terminal (and to any CI log that ran it),
# which is exactly how a default credential ends up in a shell history file.

set -euo pipefail

DOCKER_IMAGE="${DOCKER_IMAGE:-yourusername/rag-chatbot:latest}"
CONTAINER_NAME="${CONTAINER_NAME:-rag-chatbot}"
PORT="${PORT:-8000}"

if ! command -v docker &> /dev/null; then
    echo "Error: Docker is not installed." >&2
    exit 1
fi

if [ ! -f .env ]; then
    echo "Error: no .env file found." >&2
    echo "Copy .env.example to .env and fill in your keys:" >&2
    echo "    cp .env.example .env" >&2
    echo >&2
    echo "Generate the two secrets with:" >&2
    echo "    python -c \"import secrets; print(secrets.token_urlsafe(48))\"" >&2
    exit 1
fi

# Fail fast on the placeholder values rather than starting a container that
# will refuse to boot (Config.validate_env_vars rejects them anyway).
for required in COHERE_API_KEY PINECONE_API_KEY JWT_SECRET_KEY HOST_PASSWORD; do
    if ! grep -qE "^${required}=.+" .env; then
        echo "Error: ${required} is not set in .env" >&2
        exit 1
    fi
    if grep -qE "^${required}=(your_|change_me|placeholder)" .env; then
        echo "Error: ${required} still holds a placeholder value in .env" >&2
        exit 1
    fi
done

echo "Stopping any existing container..."
docker rm -f "$CONTAINER_NAME" 2>/dev/null || true

echo "Pulling $DOCKER_IMAGE..."
docker pull "$DOCKER_IMAGE"

echo "Starting container..."
docker run -d \
  --name "$CONTAINER_NAME" \
  -p "${PORT}:8000" \
  --env-file .env \
  -v rag_data:/app/data \
  "$DOCKER_IMAGE"

echo
echo "Started. App:     http://localhost:${PORT}"
echo "         Health:  http://localhost:${PORT}/health"
echo "         Logs:    docker logs -f ${CONTAINER_NAME}"
echo "         Stop:    docker stop ${CONTAINER_NAME}"
echo
echo "Admin username is HOST_USERNAME from your .env; the password is the"
echo "HOST_PASSWORD you set there."
