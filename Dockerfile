# Container image for the API (uvicorn + FastAPI) and the React UI it serves.
# Built by docker-compose.yml.

# Stage 1 builds the UI. Node is only needed here, so it does not end up in the final image.
FROM node:22-slim AS ui

# Separate folder for the UI sources.
WORKDIR /ui

# Lockfile first, so the dependency layer is cached until a dependency changes.
COPY ui/package.json ui/package-lock.json ./
# "ci" installs exactly the locked versions (or fails), unlike "install".
RUN npm ci
# UI source code.
COPY ui ./
# Type check + bundle; the result is static files in /ui/dist.
RUN npm run build

# Stage 2 is the image that runs.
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
# Only the finished bundle from stage 1.
COPY --from=ui /ui/dist ./ui
# The package lives in site-packages here, so the repo-relative default folders do not exist.
# data/ (source list + PDFs) is mounted by docker-compose.yml.
ENV PO_RAG_UI_DIR=/app/ui \
    PO_RAG_DATA_DIR=/app/data

# Run as an unprivileged user: a compromised process cannot modify the image's files.
RUN useradd --create-home --uid 10001 app
USER app

# Document the port uvicorn listens on (compose maps it to the host).
EXPOSE 8000

# Start the app via its factory; 0.0.0.0 so the port is reachable from outside the container.
CMD ["uvicorn", "--factory", "po_rag.api.app:create_app", "--host", "0.0.0.0", "--port", "8000"]
