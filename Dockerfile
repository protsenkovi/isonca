# Dockerfile
FROM pytorch/pytorch:2.11.0-cuda13.0-cudnn9-devel

ARG USER=developer
ARG GROUP=developer
ARG UID=1000
ARG GID=1000

USER root

RUN apt-get update && apt-get install -y wget xz-utils rsync openssh-client && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

RUN if getent group ${GID}; then groupmod -n ${GROUP} $(getent group ${GID} | cut -d: -f1); else groupadd --gid ${GID} ${GROUP}; fi && \
    if id -u ${UID} >/dev/null 2>&1; then usermod -l ${USER} -d /home/${USER} -m $(id -un ${UID}); else useradd --shell /bin/bash --uid ${UID} --gid ${GID} --create-home ${USER}; fi

RUN cat <<'EOF' > /usr/local/bin/create_env
#!/bin/bash
if [ -z "$1" ]; then
  echo "Error: Please provide an environment name."
  exit 1
fi
ENV_NAME=$1
DISPLAY_NAME=${2:-$ENV_NAME}
uv venv --system-site-packages "$ENV_NAME"
source "$ENV_NAME/bin/activate"
uv pip install ipykernel
python -m ipykernel install --user --name="$ENV_NAME" --display-name="$DISPLAY_NAME"
EOF

RUN chmod +x /usr/local/bin/create_env

RUN mkdir -p /wd && chown ${USER}:${GROUP} /wd

RUN uv pip install --break-system-packages --system --no-cache jupyterlab pyyaml tqdm matplotlib

USER ${USER}
WORKDIR /wd
EXPOSE 8888

CMD ["jupyter", "lab", "--ip", "0.0.0.0", "--no-browser"]