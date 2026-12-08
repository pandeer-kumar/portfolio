# portfolio

Source for the public portfolio at **https://portfolio.abhishek-kumar.org**, served from a container in the home lab.

## Layout

| Path | What it is |
| --- | --- |
| `site/index.html` | Page markup |
| `site/assets/styles.css` | Styles (light/dark themes, scroll scenes) |
| `site/assets/main.js` | Scroll-driven scenes and theme toggle |
| `Dockerfile`, `nginx.conf`, `security-headers.conf` | Image: non-root nginx on port 8080, read-only friendly, `/healthz` endpoint |
| `deploy/docker-compose.yml` | Home lab stack: portfolio + Cloudflare Tunnel + Watchtower |
| `.github/workflows/docker.yml` | Builds a multi-arch image and pushes it to `ghcr.io/pandeer-kumar/portfolio` on `main` |

## Run locally

```bash
docker build -t portfolio .
docker run --rm -p 8080:8080 portfolio
# open http://localhost:8080
```

Or without Docker: `python3 -m http.server -d site 8080`.

## Deploy to the home lab

1. Push to `main`. GitHub Actions publishes `ghcr.io/pandeer-kumar/portfolio:latest`.
2. Make the GHCR package public once (GitHub > Packages > portfolio > Package settings > Change visibility), or run `docker login ghcr.io` on the host.
3. In Cloudflare Zero Trust, create a tunnel and add the public hostname `portfolio.abhishek-kumar.org` → `http://portfolio:8080`. Copy the tunnel token.
4. On the lab host:

   ```bash
   git clone https://github.com/pandeer-kumar/portfolio && cd portfolio/deploy
   cp .env.example .env   # paste CLOUDFLARE_TUNNEL_TOKEN
   docker compose up -d
   ```

Watchtower checks GHCR every 5 minutes and restarts the container on a new image, so later deploys are just a push to `main`.

Check health on the host: `curl http://127.0.0.1:8080/healthz`.
