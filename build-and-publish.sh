#!/usr/bin/env bash
set -euo pipefail

IMAGE=${1:-face-filters:latest}

docker compose build --no-cache
docker tag face-filters-face-filters:latest "$IMAGE"

echo "Built and tagged $IMAGE"
# Uncomment the following line to push
# docker push "$IMAGE"
