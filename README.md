# portfolio

Source for the public portfolio, published in two places from the same `site/` folder:

- **https://portfolio.abhishek-kumar.org**, served from a container in the home lab.
- **https://pandeer-kumar.github.io/portfolio/**, deployed by `.github/workflows/pages.yml` (Settings → Pages → Source: GitHub Actions).

All paths in `site/` are relative (the blog scripts derive the site root from their own URL), so the same files work at a domain root and under `/portfolio/`.

## Layout

| Path | What it is |
| --- | --- |
| `site/index.html` | Page markup |
| `site/assets/styles.css` | Styles (light/dark themes, scroll scenes) |
| `site/assets/main.js` | Scroll-driven scenes and theme toggle |
| `site/blog/` | Blog: `index.html` lists posts, `read.html` renders one post as a single page with contents, progress bar and Mermaid diagrams |
| `site/homelab/index.html`, `site/assets/homelab.js` | Home lab page: how the self-hosted copy is networked, protected and deployed (design only, no configuration values) |
| `site/blog/<yyyy-mm-dd>-<slug>/index.md` | One post: frontmatter, then the whole article |
| `site/assets/vendor/` | Self-hosted marked and mermaid (CSP allows scripts from `'self'` only) |
| `scripts/build-blog.py` | Validates post frontmatter, length, sections and diagrams, and writes `site/blog/manifest.json` |
| `topics.md`, `wishlist.md` | Posts already published, and requested topics for the weekly digest |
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

After adding or editing a blog post, run `python3 scripts/build-blog.py` and commit the regenerated `site/blog/manifest.json`. CI runs it with `--check` and fails if content is invalid or the manifest is stale.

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
