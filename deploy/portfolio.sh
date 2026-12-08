#!/usr/bin/env bash
# Run (or update) the portfolio on the home lab.
# Access is decided by Traefik labels, as in the lab's architecture doc:
#   public  -> no middleware label, network "public"   (anyone can open it)
#   auth    -> middlewares=authelia@docker, network "proxy" (Authelia login first)
# The wildcard DNS record and cloudflared ingress (*.abhishek-kumar.org -> Traefik :8000)
# already cover portfolio.abhishek-kumar.org, so nothing changes in Cloudflare.
#
# Install:  cp deploy/portfolio.sh ~/services/portfolio.sh && chmod +x ~/services/portfolio.sh
# Run/update (after each push to main):  ~/services/portfolio.sh          # public (default)
#                                        ~/services/portfolio.sh auth     # behind Authelia
set -euo pipefail

MODE=${1:-public}
NAME=portfolio
IMAGE=ghcr.io/pandeer-kumar/portfolio:latest
HOST=portfolio.abhishek-kumar.org

case "$MODE" in
  public) NETWORK=public; AUTH_LABEL=() ;;
  auth)   NETWORK=proxy;  AUTH_LABEL=(-l "traefik.http.routers.$NAME.middlewares=authelia@docker") ;;
  *) echo "usage: $0 [public|auth]" >&2; exit 1 ;;
esac

if ! docker network inspect "$NETWORK" >/dev/null 2>&1; then
  echo "Docker network '$NETWORK' is missing. One-time setup:" >&2
  echo "  docker network create $NETWORK && docker network connect $NETWORK traefik" >&2
  exit 1
fi

docker pull "$IMAGE"
docker rm -f "$NAME" >/dev/null 2>&1 || true   # labels can't change on a running container

docker run -d --name "$NAME" --restart unless-stopped \
  --network "$NETWORK" \
  --read-only --tmpfs /tmp \
  --cap-drop ALL --security-opt no-new-privileges:true \
  -l traefik.enable=true \
  -l "traefik.docker.network=$NETWORK" \
  -l "traefik.http.routers.$NAME.rule=Host(\`$HOST\`)" \
  -l "traefik.http.routers.$NAME.entrypoints=web" \
  -l "traefik.http.services.$NAME.loadbalancer.server.port=8080" \
  "${AUTH_LABEL[@]}" \
  "$IMAGE"

docker image prune -f >/dev/null
echo "Started $NAME ($MODE) at https://$HOST"
echo "Local check: curl -s -H 'Host: $HOST' localhost:8000/healthz"
