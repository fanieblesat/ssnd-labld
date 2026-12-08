#!/bin/sh
# Build the image (from the repository root):  sh docker/build.sh
set -e
docker build -t fnatencio/ssnd:py312-grb14 -f docker/Dockerfile .
docker run --rm fnatencio/ssnd:py312-grb14 sh -c 'python -c "import gurobipy; print(\"gurobipy\", gurobipy.gurobi.version())"; irace --version | head -3'
