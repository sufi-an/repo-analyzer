#!/usr/bin/env bash
set -e

# Wait for Postgres to accept connections
echo "Waiting for postgres at $POSTGRES_HOST:$POSTGRES_PORT..."
while ! python -c "import socket; s=socket.socket(); s.settimeout(2); s.connect(('$POSTGRES_HOST', $POSTGRES_PORT))" 2>/dev/null; do
  sleep 1
done
echo "Postgres is ready."

# Apply migrations
python manage.py migrate --noinput

# Execute the CMD from Dockerfile (or override)
exec "$@"