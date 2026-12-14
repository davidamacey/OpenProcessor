# Cloud box and one-click listings

Everything here is wired and tested without a cloud account. **Nothing is published or submitted**: the vendor steps are owner steps (deployment plan, section 14, questions 5 and 9). The user pages are `docs-site/docs/deployment/cloud.mdx` and `docs-site/docs/getting-started/one-click.mdx`.

| File | What it is |
|---|---|
| `first-boot.sh` | Runs once per instance from cloud-init: checks for a GPU, installs Docker and the NVIDIA Container Toolkit if missing, runs the installer with `--footprint` (no `--layout`, so a cloud box gets the default `home` layout: one combined `api` container, 8 in all), publishes the web app and keeps the owner's one-time link |
| `motd.sh` | The login banner `/etc/update-motd.d/90-openprocessor`: progress, address, model licences and, only while the owner has not set up, the setup link |
| `model-licences.tsv` | The one table of model licences the banner and `/usr/share/doc/openprocessor/model-licences.txt` are made from; a test keeps it equal to `ATTRIBUTION.md` |
| `user-data.yaml` | **Generated** cloud-init document (`scripts/release/render_cloud_init.py`): user data on AWS and DigitalOcean, vendor data on Vultr |
| `vultr/vendor-data.yaml` | The same document, generated, for Vultr's cloud-init vendor-data route |
| `digitalocean/` | Packer template for a DigitalOcean Marketplace 1-Click image (`packer validate` passes) |
| `listing.md` | The listing text shared by every marketplace |

Regenerate after editing a source file: `scripts/release/render_cloud_init.py` (`--check` fails when the generated files are stale; `tests/deploy/test_cloud_init.py` runs it).

Dependency: `first-boot.sh` passes `--footprint` to the installer, which lane `c-dep8` adds. Until that lane is merged the installer rejects the flag.

Not built here (needs an AWS account, or is a later lane): the AWS AMI itself (its Packer template exists), the CloudFormation launch-stack template and its S3 bucket, the Caddy HTTPS edge (`docker-compose.edge.yml`), the Cropwright "Setting up" page and the `models` row counts of `GET /curation/system/status` and the store manifest generator (`scripts/release/render_store_manifests.py`).

The manual workflow `.github/workflows/cloud-images.yml` (dispatch only, never on push) validates the templates and, with `build=true` and the repository secrets `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` or `DIGITALOCEAN_TOKEN` set by the owner, runs the build.
