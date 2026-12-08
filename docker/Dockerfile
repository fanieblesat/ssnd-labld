# Image for the LABLD experiments on a shared server: Python 3.12 + gurobipy 14 + R with irace.
# The code, the data and the Gurobi licence are mounted at run time (docker/run.sh), so a
# "git pull" on the host is enough after a code change; rebuild only when requirements.txt changes.
FROM python:3.12-slim-bookworm

RUN apt-get update \
 && apt-get install -y --no-install-recommends r-base-core r-base-dev make g++ procps libuv1-dev \
 && rm -rf /var/lib/apt/lists/*
RUN Rscript -e 'install.packages("irace", repos = "https://cloud.r-project.org"); if (!requireNamespace("irace", quietly = TRUE)) quit(status = 1)' \
 && ln -s "$(Rscript -e 'cat(system.file(package = "irace", "bin", "irace"))')" /usr/local/bin/irace

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt "gurobipy>=14,<15"

ENV GRB_LICENSE_FILE=/licence/gurobi.lic \
    HOME=/tmp \
    PYTHONUNBUFFERED=1
WORKDIR /code
