# AWS Marketplace AMI of OpenProcessor (with Cropwright), built with the amazon-ebs builder.
#
# Build:  packer init deploy/cloud/aws && packer build -var openprocessor_version=X.Y.Z deploy/cloud/aws
# with AWS credentials in the environment (AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, or a profile). No
# credential, account id or key is in this file. Nothing here is submitted: the seller steps are in README.md.
#
# Same provisioning as ../digitalocean/openprocessor.pkr.hcl: the image holds only the first-boot hook, the
# banner and the licence table (the files in deploy/cloud/, shared, never copied). Images are pulled and
# engines are built for the instance's own GPU at first boot.
# AWS Marketplace rules (no encrypted snapshot, no passwords or keys, built in us-east-1, region-agnostic):
# https://docs.aws.amazon.com/marketplace/latest/userguide/product-and-ami-policies.html

variable "openprocessor_version" {
  type        = string
  description = "The release the image installs, X.Y.Z without the v."
}

variable "region" {
  type        = string
  default     = "us-east-1"
  description = "The build region. AWS Marketplace requires us-east-1."
}

variable "instance_type" {
  type        = string
  default     = "g6.xlarge"
  description = "A GPU instance size for the build (needs a G and VT on-demand vCPU quota above 0)."
}

variable "source_ami_name" {
  type        = string
  default     = "Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 24.04) *"
  description = "Name filter of the base AMI: AWS Deep Learning Base GPU AMI, Ubuntu 24.04 (carries the NVIDIA driver)."
}

variable "source_ami_owners" {
  type        = list(string)
  default     = ["amazon"]
  description = "Who owns the base AMI. Never leave this empty: the filter must name its owner."
}

variable "volume_size_gb" {
  type        = number
  default     = 100
  description = "Root volume size: first boot pulls about 25 GB of images and builds engines."
}

locals {
  image_name = "openprocessor-${var.openprocessor_version}-${formatdate("YYYYMMDD", timestamp())}"
}

source "amazon-ebs" "gpu" {
  region        = var.region
  instance_type = var.instance_type
  ami_name      = local.image_name
  ssh_username  = "ubuntu"

  source_ami_filter {
    filters = {
      name                = var.source_ami_name
      root-device-type    = "ebs"
      virtualization-type = "hvm"
    }
    owners      = var.source_ami_owners
    most_recent = true
  }

  # A marketplace AMI must not be encrypted and must be IMDSv2-only.
  encrypt_boot = false
  imds_support = "v2.0"
  metadata_options {
    http_endpoint = "enabled"
    http_tokens   = "required"
  }

  launch_block_device_mappings {
    device_name           = "/dev/sda1"
    volume_size           = var.volume_size_gb
    volume_type           = "gp3"
    delete_on_termination = true
  }

  tags = {
    Name    = local.image_name
    Project = "openprocessor"
  }
}

build {
  sources = ["source.amazon-ebs.gpu"]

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

  provisioner "file" {
    content     = "#!/bin/bash\nexec /usr/local/sbin/openprocessor-first-boot\n"
    destination = "/tmp/001_onboot"
  }

  provisioner "shell" {
    execute_command = "sudo -n bash '{{ .Path }}'"
    inline = [
      "install -D -m 0755 /tmp/openprocessor-first-boot /usr/local/sbin/openprocessor-first-boot",
      "install -D -m 0755 /tmp/90-openprocessor /etc/update-motd.d/90-openprocessor",
      "install -D -m 0644 /tmp/model-licences.tsv /etc/openprocessor/model-licences.tsv",
      "install -D -m 0644 /tmp/cloud.env /etc/openprocessor/cloud.env",
      "install -D -m 0755 /tmp/001_onboot /var/lib/cloud/scripts/per-instance/001_onboot",
      "rm -f /tmp/openprocessor-first-boot /tmp/90-openprocessor /tmp/model-licences.tsv /tmp/cloud.env /tmp/001_onboot",
    ]
  }

  # No baked keys, passwords, history or cloud-init state: each instance gets its own at first boot.
  provisioner "shell" {
    execute_command = "sudo -n bash '{{ .Path }}'"
    inline = [
      "rm -f /home/ubuntu/.ssh/authorized_keys /root/.ssh/authorized_keys /etc/ssh/ssh_host_*",
      "passwd -l root",
      "cloud-init clean --logs --seed",
      "rm -f /home/ubuntu/.bash_history /root/.bash_history",
      "find /var/log -type f -exec truncate -s 0 {} +",
    ]
  }
}
