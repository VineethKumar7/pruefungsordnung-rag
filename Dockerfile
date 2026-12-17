# Container image for the API (uvicorn + FastAPI). Built by docker-compose.yml.

# Slim Debian base with the minimum Python version the project supports.
FROM python:3.11-slim

# No .pyc files in the image, and unbuffered logs so `docker compose logs` shows them live.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# All app files live here.
WORKDIR /app

# Copy only what the install needs first, so this layer is cached until dependencies change.
COPY pyproject.toml README.md ./
# Source code (needed by the package build; changes here rebuild from this layer on).
COPY src ./src
# Install the package and runtime deps (no dev tools in the production image).
RUN pip install .

# Run as an unprivileged user: a compromised process cannot modify the image's files.
RUN useradd --create-home --uid 10001 app
USER app

# Document the port uvicorn listens on (compose maps it to the host).
EXPOSE 8000

# Start the app via its factory; 0.0.0.0 so the port is reachable from outside the container.
CMD ["uvicorn", "--factory", "po_rag.api.app:create_app", "--host", "0.0.0.0", "--port", "8000"]
