# syntax=docker/dockerfile:1
#
# Workflow image: Python environment + JupyterLab (+ workflow code in the release target).
#
#   release (default)  environment and code. Built for linux/amd64 and linux/arm64 by
#                      .github/workflows/docker-image.yml and published as ghcr.io/bkieft-usa/jgi-integration.
#   dev                environment only, with the dev dependency group (pytest); docker-compose-dev mounts your
#                      checkout at /home/jovyan/work/jgi_integration:
#                        docker build --target dev -t ghcr.io/bkieft-usa/jgi-integration:dev -f docker/Dockerfile .
#
# The build context is the repository root (see .dockerignore).
#
# Size: compilers live only in the build stage (hdbscan has no arm64 wheel and is compiled there), the base is
# Debian slim with one Python, and the environment holds only the packages in venv/pyproject.toml, without
# their test suites. The base is pinned by digest so its layers, and every layer above them, stay the same from
# one release to the next: users then download only what changed. To update it, replace the digest with the
# one `docker buildx imagetools inspect python:3.11-slim-trixie` prints.
ARG PYTHON_IMAGE=python:3.11-slim-trixie@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.10.6

FROM ${UV_IMAGE} AS uv

######## Build stage: the Python environment in /opt/venv ##############################################
FROM ${PYTHON_IMAGE} AS env-build
RUN apt-get update && \
    apt-get install -y --no-install-recommends build-essential && \
    rm -rf /var/lib/apt/lists/*
COPY --from=uv /uv /usr/local/bin/uv
# use the base image's Python (never download one), compile bytecode now so imports are fast in every new
# container, and copy files rather than hard-link them from the cache
ENV UV_PYTHON_DOWNLOADS=never \
    UV_PYTHON=/usr/local/bin/python3.11 \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy
WORKDIR /tmp/env
COPY venv/pyproject.toml venv/uv.lock ./

# Packages' own test suites are not needed to run them. dash ships a legacy JupyterLab source extension (only
# for inline Dash in notebooks, unused here); removing it stops JupyterLab from prompting for a rebuild. The
# kernel spec goes inside the environment, so it is copied along with it.
FROM env-build AS env-release
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-install-project --no-dev && \
    find /opt/venv/lib/python3.11/site-packages -mindepth 2 -type d -name tests -prune -exec rm -rf {} + && \
    rm -f /opt/venv/share/jupyter/lab/extensions/dash-jupyterlab.tgz && \
    /opt/venv/bin/python -m ipykernel install --prefix /opt/venv --name jgi-integration --display-name "JGI Integration"

# dev = release environment + the dev dependency group
FROM env-release AS env-dev
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-install-project --inexact

######## Runtime base: user, paths, JupyterLab settings #################################################
FROM ${PYTHON_IMAGE} AS runtime
# tini runs as PID 1: it passes Ctrl+C / docker stop on to JupyterLab and reaps finished kernels and terminals
RUN apt-get update && \
    apt-get install -y --no-install-recommends tini && \
    rm -rf /var/lib/apt/lists/* && \
    useradd --create-home --uid 1000 --gid 100 --shell /bin/bash jovyan

ENV HOME=/home/jovyan \
    WORK=/home/jovyan/work \
    REPO=/home/jovyan/work/jgi_integration \
    VIRTUAL_ENV=/opt/venv \
    SHELL=/bin/bash \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/home/jovyan/.cache/matplotlib
ENV PATH="${VIRTUAL_ENV}/bin:${REPO}/bin:${PATH}" \
    PYTHONPATH="${REPO}" \
    JGI_CONFIG_DIR="${WORK}/input_data/config"
# Login shells (JupyterLab terminals, `bash -lc` in scripts/slurm_run.sbatch) source /etc/profile, which resets
# PATH on Debian: put the environment and jgi-integrate back in front.
RUN printf 'export PATH="%s/bin:%s/bin:$PATH"\n' "${VIRTUAL_ENV}" "${REPO}" > /etc/profile.d/jgi-integration.sh && \
    mkdir -p ${REPO} ${MPLCONFIGDIR} ${HOME}/.jupyter && \
    chown -R jovyan:users ${HOME}

USER jovyan
WORKDIR ${WORK}
######## Ports: 8888 = JupyterLab, 8050 = integration explorer
EXPOSE 8888 8050
ENTRYPOINT ["tini", "-g", "--"]
CMD ["jupyter", "lab"]

######## dev: environment only (the checkout is mounted) ################################################
FROM runtime AS dev
COPY --from=env-dev /opt/venv /opt/venv
COPY --chown=jovyan:users docker/jupyter_server_config.py ${HOME}/.jupyter/jupyter_server_config.py

######## release: environment + workflow code (the default target) ######################################
FROM runtime AS release
COPY --from=env-release /opt/venv /opt/venv
COPY --chown=jovyan:users docker/jupyter_server_config.py ${HOME}/.jupyter/jupyter_server_config.py
COPY --chown=jovyan:users . ${REPO}
RUN cp ${REPO}/notebooks/workflow.ipynb ${WORK}/

# Commit the image was built from; recorded in each run's run_manifest.json (the image has no .git).
ARG GIT_SHA=""
ENV JGI_GIT_SHA=${GIT_SHA}
