# The DigitalOcean builder is a plugin since Packer 1.8.7; `packer init digitalocean/` installs it.
# https://developer.hashicorp.com/packer/integrations/digitalocean/digitalocean
packer {
  required_plugins {
    digitalocean = {
      version = ">= 1.0.4"
      source  = "github.com/digitalocean/digitalocean"
    }
  }
}
