#!/bin/sh
# Start one detached container pinned to given CPUs, named as on the server:
#   fnatencio_ssnd_<tag>_cpu<first>_<last>
# Usage (from the repository root):
#   sh docker/run.sh <tag> <cpuset> <memory> <command ...>
#   sh docker/run.sh check 4 4g python -c "import gurobipy as gp; gp.Model().optimize()"
# Mounts: this repository -> /code, $SSND_DATA (default ~/ssnd/data) -> /data,
#         $SSND_RESULTS (default ~/ssnd/results) -> /results, $GRB_LIC (default ~/gurobi.lic) -> /licence.
set -e
TAG=$1; CPUS=$2; MEM=$3; shift 3
DATA=${SSND_DATA:-$HOME/ssnd/data}
RES=${SSND_RESULTS:-$HOME/ssnd/results}
LIC=${GRB_LIC:-$HOME/gurobi.lic}
[ -f "$LIC" ] || { echo "licence file $LIC not found"; exit 1; }
mkdir -p "$DATA" "$RES"
FIRST=$(echo "$CPUS" | tr ',-' '  ' | awk '{print $1}')
LAST=$(echo "$CPUS" | tr ',-' '  ' | awk '{print $NF}')
NAME=fnatencio_ssnd_${TAG}_cpu$(echo "$CPUS" | tr "," "_")
docker run -d --name "$NAME" \
  --cpuset-cpus "$CPUS" --memory "$MEM" \
  --user "$(id -u):$(id -g)" \
  -v "$PWD":/code -v "$DATA":/data -v "$RES":/results \
  -v "$(dirname "$LIC")/$(basename "$LIC")":/licence/gurobi.lic:ro \
  fnatencio/ssnd:py312-grb14 "$@"
echo "started $NAME   (logs: docker logs -f $NAME)"
