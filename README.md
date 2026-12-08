# portfolio

Source for the public portfolio at **https://portfolio.abhishek-kumar.org**, served from a container in the home lab.

## Layout

| Path | What it is |
| --- | --- |
| `site/index.html` | Page markup |
| `site/assets/styles.css` | Styles (light/dark themes, scroll scenes) |
| `site/assets/main.js` | Scroll-driven scenes and theme toggle |
| `Dockerfile`, `nginx.conf`, `security-headers.conf` | Image: non-root nginx on port 8080, read-only friendly, `/healthz` endpoint |
| `deploy/portfolio.sh` | Runs or updates the container on the home lab (public or behind Authelia) |
| `deploy/docker-compose.yml` | Compose version of the same settings |
| `.github/workflows/docker.yml` | Builds a multi-arch image and pushes it to `ghcr.io/pandeer-kumar/portfolio` on `main` |

## Run locally

```bash
docker build -t portfolio .
docker run --rm -p 8080:8080 portfolio
# open http://localhost:8080
```

Or without Docker: `python3 -m http.server -d site 8080`.

## Deploy to the home lab

The lab already routes `*.abhishek-kumar.org` through the Cloudflare tunnel to Traefik on `localhost:8000`, so no DNS or tunnel change is needed. Traefik labels decide access:

| Mode | Labels | Network |
| --- | --- | --- |
| `public` (default) | no `middlewares` label | `public` |
| `auth` | `traefik.http.routers.portfolio.middlewares=authelia@docker` | `proxy` |

On the laptop:

```bash
git clone https://github.com/pandeer-kumar/portfolio ~/src/portfolio
mkdir -p ~/services && cp ~/src/portfolio/deploy/portfolio.sh ~/services/portfolio.sh
~/services/portfolio.sh            # public
# ~/services/portfolio.sh auth     # behind the Authelia login
```

If the `public` network is missing, create it once: `docker network create public && docker network connect public traefik`.

Each push to `main` publishes a new image to GHCR; re-run `~/services/portfolio.sh` to roll it out. Check locally with `curl -H 'Host: portfolio.abhishek-kumar.org' localhost:8000/healthz`.
