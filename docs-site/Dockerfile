# Multi-stage build: Node.js build -> nginx:alpine serve, non-root.
FROM node:26-alpine@sha256:6bd9ab43c0ec0190ca7b2d193906cb8b7edf6e7f4afa43ddeccd6452710bffb5 AS build
WORKDIR /app

COPY package*.json ./
# the package that stands in for the HTML minifier (stubs/no-html-minifier/index.js says why)
COPY stubs ./stubs
RUN --mount=type=cache,target=/root/.npm npm ci

COPY . .
RUN npm run build

# nginx-unprivileged: listens on 8080 as a non-root user out of the box,
# same base family as the other project images.
FROM nginxinc/nginx-unprivileged:1.31-alpine@sha256:b5047b9b76845eac124358373c6852377c52e4b05834a47647e955dd91cb8f1e

LABEL org.opencontainers.image.title="OpenProcessor Documentation" \
      org.opencontainers.image.description="Docusaurus documentation site for OpenProcessor" \
      org.opencontainers.image.vendor="OpenProcessor Contributors" \
      org.opencontainers.image.licenses="AGPL-3.0-or-later" \
      org.opencontainers.image.source="https://github.com/davidamacey/OpenProcessor"

# The site is built for baseUrl /OpenProcessor/ (site.config.ts), so it is served
# from that subpath, exactly as GitHub Pages will serve it.
COPY --from=build /app/build /usr/share/nginx/html/OpenProcessor
COPY nginx.conf /etc/nginx/conf.d/default.conf

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
  CMD ["sh", "-c", "wget --quiet --tries=1 --spider http://127.0.0.1:8080/ || exit 1"]
