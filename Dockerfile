# Two images from one checkout:
#   docker build -t akern:dev .                         the agent
#   docker build -t akern-proxy:dev --target proxy .    the model proxy, with the Claude CLI
#
# Everything akern needs is in /opt/agent, including its own Python, so another image can take
# it with COPY --from=akern:dev /opt/agent /opt/agent. It needs glibc, so not Alpine.
FROM python:3.14-slim-bookworm AS build
RUN pip install --no-cache-dir --root-user-action=ignore uv
COPY pyproject.toml uv.lock README.md /src/
WORKDIR /src
# A standalone Python, unlike the image's own, runs from any folder and on any glibc system.
RUN UV_PYTHON_INSTALL_DIR=/py uv python install 3.14 \
 && mkdir -p /opt/agent/bin \
 && cp -a "$(dirname "$(dirname "$(realpath "$(UV_PYTHON_INSTALL_DIR=/py uv python find --managed-python 3.14)")")")" /opt/agent/python \
 && uv export --frozen --no-dev --extra tui --no-emit-project -q -o /tmp/requirements.txt \
 && uv pip install --python /opt/agent/python/bin/python3.14 --target /opt/agent/site --require-hashes -r /tmp/requirements.txt
RUN for entry in akern:akern akern-tui:akern.tui akern-acp:akern.acp akern-proxy:akern_proxy; do \
      printf '%s\n' '#!/bin/sh' 'root=$(dirname "$(readlink -f "$0")")/..' \
        "PYTHONPATH=\"\$root/site\" exec \"\$root/python/bin/python3.14\" -P -m ${entry#*:} \"\$@\"" \
        > "/opt/agent/bin/${entry%%:*}"; done; chmod 755 /opt/agent/bin/*
COPY README.md FRONTENDS.md /opt/agent/site/
COPY akern /opt/agent/site/akern
COPY akern_proxy /opt/agent/site/akern_proxy
RUN /opt/agent/python/bin/python3.14 -m compileall -q /opt/agent/site

FROM node:22-bookworm-slim AS claude
ARG CLAUDE_VERSION=2.1.358
WORKDIR /claude
# npm checks the package against the registry's published hash.
RUN arch=$(node -p process.arch) \
 && npm pack --silent "@anthropic-ai/claude-code-linux-$arch@$CLAUDE_VERSION" \
 && tar -xzf *.tgz --no-same-owner && install -m755 package/claude /usr/local/bin/claude

FROM debian:bookworm-slim AS proxy
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates && rm -rf /var/lib/apt/lists/*
RUN useradd -m akern
COPY --from=build /opt/agent /opt/agent
COPY --from=claude /usr/local/bin/claude /usr/local/bin/claude
ENV PATH=/opt/agent/bin:/usr/local/bin:/usr/bin:/bin \
    DISABLE_UPDATES=1 DISABLE_TELEMETRY=1 DISABLE_ERROR_REPORTING=1
USER akern
WORKDIR /home/akern
CMD ["akern-proxy", "serve", "--port", "8377"]

FROM debian:bookworm-slim AS agent
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates git && rm -rf /var/lib/apt/lists/*
COPY --from=build /opt/agent /opt/agent
ENV PATH=/opt/agent/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
# nuthouse offers a model proxy here.
ENV AKERN_BASE_URL=http://127.0.0.1:8377/v1
CMD ["akern-tui"]
