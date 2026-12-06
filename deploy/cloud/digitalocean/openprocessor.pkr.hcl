# DigitalOcean Marketplace 1-Click image of OpenProcessor (with Cropwright).
#
# Build:  packer init deploy/cloud/digitalocean && packer build \
#           -var openprocessor_version=X.Y.Z -var base_image=<GPU base image slug> -var droplet_size=<GPU size slug> \
#           deploy/cloud/digitalocean
# with DIGITALOCEAN_TOKEN set. Nothing here is submitted: the vendor portal steps are in README.md.
#
# The image holds only the first-boot hook, the banner and the licence table (the same files as the
# cloud-init user data, deploy/cloud/user-data.yaml). Images are pulled and engines are built for the
# Droplet's own GPU at first boot, because a marketplace image cannot know which GPU it will run on.
# DigitalOcean's validation scripts (marketplace-partners, Apache-2.0) run last, pinned by commit and checksum.

variable "do_token" {
  type      = string
  sensitive = true
  default   = env("DIGITALOCEAN_TOKEN")
}

variable "openprocessor_version" {
  type        = string
  description = "The release the image installs, X.Y.Z without the v."
}

variable "base_image" {
  type        = string
  description = "A DigitalOcean GPU base image slug that carries the NVIDIA driver (see README.md)."
}

variable "droplet_size" {
  type        = string
  description = "The GPU Droplet size slug the image is built on (see README.md)."
}

variable "region" {
  type    = string
  default = "nyc2"
}

# The partner repository's commit and the SHA-256 of the scripts at that commit.
variable "partners_commit" {
  type    = string
  default = "fb9f872e7ade13b530da5ef2b7a3e7938c0f3774"
}

variable "partners_scripts" {
  type = map(string)
  default = {
    "90-cleanup.sh"        = "5e2fe7ce30892a26ed2731238d9f26c40ae8b1084b070ce095f3b99ab1a2cc81"
    "99-img-check.sh"      = "91ff2b1880439c97ccdc49554c5ed8901b89ef250c8ac5fffe52811c68abac49"
    "991-gpu-img-check.sh" = "1246a05f09207b3d9e8b08ff1f27d4797bc65fe9701872e313b88440e5093b05"
  }
}

locals {
  image_name = "openprocessor-${var.openprocessor_version}-${formatdate("YYYYMMDD", timestamp())}"
}

source "digitalocean" "gpu" {
  api_token     = var.do_token
  image         = var.base_image
  region        = var.region
  size          = var.droplet_size
  ssh_username  = "root"
  snapshot_name = local.image_name
}

build {
  sources = ["source.digitalocean.gpu"]

  provisioner "shell" {
    inline = ["cloud-init status --wait"]
  }

  provisioner "file" {
    source      = "${path.root}/../first-boot.sh"
    destination = "/tmp/openprocessor-first-boot"
  }

  provisioner "file" {
    source      = "${path.root}/../motd.sh"
    destination = "/tmp/90-openprocessor"
  }

  provisioner "file" {
    source      = "${path.root}/../model-licences.tsv"
    destination = "/tmp/model-licences.tsv"
  }

  provisioner "file" {
    content     = "OP_VERSION=v${var.openprocessor_version}\nOP_FOOTPRINT=auto\n"
    destination = "/tmp/cloud.env"
  }

  # Marketplace images start their app from a cloud-init per-instance script, so each Droplet makes its
  # own secrets and owner link at first boot.
  provisioner "file" {
    content     = "#!/bin/bash\nexec /usr/local/sbin/openprocessor-first-boot\n"
    destination = "/tmp/001_onboot"
  }

  provisioner "shell" {
    inline = [
      "install -D -m 0755 /tmp/openprocessor-first-boot /usr/local/sbin/openprocessor-first-boot",
      "install -D -m 0755 /tmp/90-openprocessor /etc/update-motd.d/90-openprocessor",
      "install -D -m 0644 /tmp/model-licences.tsv /etc/openprocessor/model-licences.tsv",
      "install -D -m 0644 /tmp/cloud.env /etc/openprocessor/cloud.env",
      "install -D -m 0755 /tmp/001_onboot /var/lib/cloud/scripts/per-instance/001_onboot",
      "rm -f /tmp/openprocessor-first-boot /tmp/90-openprocessor /tmp/model-licences.tsv /tmp/cloud.env /tmp/001_onboot",
    ]
  }

  # DigitalOcean's cleanup and validation scripts, fetched at the pinned commit and checked before they run.
  provisioner "shell" {
    environment_vars = ["PARTNERS_COMMIT=${var.partners_commit}"]
    inline = flatten([
      for name, sum in var.partners_scripts : [
        "curl -fsSL https://raw.githubusercontent.com/digitalocean/marketplace-partners/$PARTNERS_COMMIT/scripts/${name} -o /tmp/${name}",
        "echo '${sum}  /tmp/${name}' | sha256sum -c -",
      ]
    ])
  }

  provisioner "shell" {
    inline = [
      "bash /tmp/90-cleanup.sh",
      "bash /tmp/99-img-check.sh",
      "bash /tmp/991-gpu-img-check.sh",
    ]
  }
}
