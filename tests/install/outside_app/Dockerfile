# An app that is not OpenProcessor: the client package and one script, nothing else of the product.
# The build context is clients/python; app.py comes from the named context `app`.
FROM python:3.13-slim-trixie@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7
COPY . /package
RUN --mount=type=cache,target=/root/.cache/pip pip install --root-user-action=ignore /package
# a named build context, not a stage
# hadolint ignore=DL3022
COPY --from=app app.py /app.py
USER 1000
ENTRYPOINT ["python", "/app.py"]
