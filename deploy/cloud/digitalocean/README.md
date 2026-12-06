# DigitalOcean

`openprocessor.pkr.hcl` builds a snapshot for a Marketplace 1-Click from DigitalOcean's `marketplace-partners` layout: the first-boot hook in cloud-init's `per-instance` folder, then DigitalOcean's own `90-cleanup.sh`, `99-img-check.sh` and the GPU image check, fetched at a pinned commit and checked against a SHA-256 before they run.

```bash
export DIGITALOCEAN_TOKEN=...            # yours; never committed
packer init deploy/cloud/digitalocean
packer build -var openprocessor_version=X.Y.Z -var base_image=<slug> -var droplet_size=<slug> deploy/cloud/digitalocean
```

Pick `base_image` (a GPU image that already carries the NVIDIA driver) and `droplet_size` (a GPU Droplet size) from DigitalOcean's current lists (`doctl compute image list --public`, `doctl compute size list`); the plan does not pin them because DigitalOcean changes the slugs. A GPU Droplet needs about 100 GB of disk: the first boot pulls about 25 GB of images and builds engines.

Open question: whether the vendor portal lets a 1-Click target GPU Droplet sizes. DigitalOcean's partner repository ships a GPU image check (`991-gpu-img-check.sh`), which suggests it does, but only the vendor portal confirms it (owner step). Until it does, the docs describe a GPU Droplet with `user-data.yaml` instead.

Check: `packer fmt -check deploy/cloud/digitalocean && packer validate -var openprocessor_version=0.6.0 -var base_image=x -var droplet_size=y -var do_token=x deploy/cloud/digitalocean` (after `packer init`).
