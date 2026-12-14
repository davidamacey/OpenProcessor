# The Amazon builder is a plugin; `packer init deploy/cloud/aws` installs it.
# https://developer.hashicorp.com/packer/integrations/hashicorp/amazon/latest/components/builder/ebs
packer {
  required_plugins {
    amazon = {
      version = ">= 1.3.0"
      source  = "github.com/hashicorp/amazon"
    }
  }
}
