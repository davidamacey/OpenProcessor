# DigitalOcean

`openprocessor.pkr.hcl` builds a snapshot for a Marketplace 1-Click from DigitalOcean's `marketplace-partners` layout: the first-boot hook in cloud-init's `per-instance` folder, then DigitalOcean's own `90-cleanup.sh`, `99-img-check.sh` and the GPU image check, fetched at a pinned commit and checked against a SHA-256 before they run.

```bash
export DIGITALOCEAN_TOKEN=...            # yours; never committed
packer init deploy/cloud/digitalocean
packer build -var openprocessor_version=X.Y.Z -var base_image=<slug> -var droplet_size=<slug> deploy/cloud/digitalocean
```

Pick `base_image` (a GPU image that already carries the NVIDIA driver) and `droplet_size` (a GPU Droplet size) from DigitalOcean's current lists (`doctl compute image list --public`, `doctl compute size list`); the plan does not pin them because DigitalOcean changes the slugs. A GPU Droplet needs about 100 GB of disk: the first boot pulls about 25 GB of images and builds engines.

Open question: whether the vendor portal lets a 1-Click target GPU Droplet sizes. DigitalOcean's partner repository ships a GPU image check (`991-gpu-img-check.sh`), which suggests it does, but only the vendor portal confirms it (owner step). Until it does, the docs describe a GPU Droplet with `user-data.yaml` instead.

Check: `packer fmt -check deploy/cloud/digitalocean && packer validate -var openprocessor_version=0.7.0 -var base_image=x -var droplet_size=y -var do_token=x deploy/cloud/digitalocean` (after `packer init`).

Builder docs read: [DigitalOcean builder](https://developer.hashicorp.com/packer/plugins/builders/digitalocean) (`api_token`, `image`, `region`, `size`; the token also comes from `DIGITALOCEAN_TOKEN`).

## Seller steps (owner)

1. A DigitalOcean account, a team and a vendor application on the Vendor Portal ([Droplet 1-Click apps](https://docs.digitalocean.com/products/marketplace/droplet-1-click-apps/), [guidelines](https://marketplace.digitalocean.com/vendors/guidelines-resources)). A free 1-Click earns nothing; the customer pays only for compute.
2. Put the API token in `DIGITALOCEAN_TOKEN` (shell or CI secret), never in a file.
3. Build the snapshot with the command above (a GPU Droplet is billed by the hour; delete failed Droplets at once, a powered-off GPU Droplet still bills). `99-img-check.sh` and the GPU check must pass.
4. Submit the snapshot in the Vendor Portal with the text of `../listing.md`, and ask there whether a 1-Click may target GPU sizes.
5. A paid License Add-On (vendor keeps 75%, [terms](https://www.digitalocean.com/legal/marketplace-vendor-terms), [license docs](https://marketplace.digitalocean.com/vendors/license-integration-docs)) needs a W-9 or W-8BEN-E and a license server; not worth building before demand is shown.

## Models and licences

The InsightFace face weights are for non-commercial research use and MobileCLIP2 is under an Apple research licence (`../model-licences.tsv`). The listing stays free; earn through paid support or a hosted service sold directly.
