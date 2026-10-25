FROM docker.io/nvidia/cuda:13.0.0-runtime-ubuntu24.04

ENV SHELL=/bin/zsh
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && \
  apt-get install -y  \
  git \
  zsh \
  build-essential \
  tmux \
  sudo && \
  rm -rf /var/lib/apt/lists/*

# uvのインストール
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

ARG USERNAME=ubuntu
RUN usermod --shell /bin/zsh ${USERNAME} && \
  echo "${USERNAME} ALL=(ALL) NOPASSWD:ALL" > /etc/sudoers.d/${USERNAME} && \
  chmod 0440 /etc/sudoers.d/${USERNAME}

USER ${USERNAME}
WORKDIR /home/${USERNAME}

RUN uv python install 3.14
