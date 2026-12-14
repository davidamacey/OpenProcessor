# AWS

`openprocessor.pkr.hcl` builds an AMI with the `amazon-ebs` builder ([Packer docs](https://developer.hashicorp.com/packer/integrations/hashicorp/amazon/latest/components/builder/ebs)). It starts from the AWS Deep Learning Base GPU AMI for Ubuntu 24.04 (which carries the NVIDIA driver), installs the same first-boot hook, banner and licence table as the DigitalOcean image (the files one level up, shared, never copied), removes keys, host keys and cloud-init state, and writes an unencrypted, IMDSv2-only AMI. Images are pulled and engines are built for the instance's GPU at first boot. Nothing has been built or submitted: no AWS account is set up.

Defaults (all variables, none is an account id or a secret):

| Variable | Default | Why |
|---|---|---|
| `region` | `us-east-1` | Marketplace builds must be in us-east-1 |
| `instance_type` | `g6.xlarge` | a GPU size; needs a quota for "Running On-Demand G and VT instances" above 0 |
| `source_ami_name` | `Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 24.04) *` | newest match through `source_ami_filter` (`most_recent`) |
| `source_ami_owners` | `["amazon"]` | the filter must name an owner |
| `volume_size_gb` | `100` | about 25 GB of images plus engines |

Check the name filter against `aws ec2 describe-images --owners amazon --filters 'Name=name,Values=Deep Learning Base*'`; AWS renames these AMIs.

## Build (owner)

```bash
export AWS_ACCESS_KEY_ID=...  AWS_SECRET_ACCESS_KEY=...   # yours (or AWS_PROFILE); never committed
packer init deploy/cloud/aws
packer validate -var openprocessor_version=X.Y.Z deploy/cloud/aws
packer build -var openprocessor_version=X.Y.Z deploy/cloud/aws
```

A build starts a GPU instance for one to two hours; check that it was terminated afterwards.

## Seller steps (owner)

1. An AWS account is the seller of record; register as a seller in AWS Partner Central / the Marketplace Management Portal ([seller guide](https://docs.aws.amazon.com/marketplace/latest/userguide/user-guide-for-sellers.html)). A free product needs no bank details and no tax form, but needs a support process (GitHub issues) and a way to keep the software patched.
2. Request the G and VT on-demand vCPU quota in the build account ([EC2 quotas](https://docs.aws.amazon.com/ec2/latest/instancetypes/ec2-instance-quotas.html)).
3. Build the AMI, scan it (no critical or high CVEs) and check the AMI rules: no passwords or built-in secrets, no encrypted snapshot, region-agnostic, under two years old ([product and AMI policies](https://docs.aws.amazon.com/marketplace/latest/userguide/product-and-ami-policies.html)).
4. Submit a free AMI product with the text of `../listing.md` ([AMI products](https://docs.aws.amazon.com/marketplace/latest/userguide/ami-products.html)).
5. Paid pricing (20% listing fee, [listing fees](https://docs.aws.amazon.com/marketplace/latest/userguide/listing-fees.html)) needs a tax form, a bank account and an eligible country, and the model-licence decision below first.

## Models and licences

The InsightFace face weights are for non-commercial research use and MobileCLIP2 is under an Apple research licence (`../model-licences.tsv`). The listing therefore stays free; earn through paid support or a hosted service sold directly, not through the image.

## Without Packer

Launch a GPU instance (`g4dn`, `g5`, `g6` or `g6e`) from the same base AMI with `../user-data.yaml` as user data, and open only port 5184 (and 22 from your address):

```bash
aws ec2 run-instances --image-id <Deep Learning Base GPU AMI, Ubuntu 24.04, of your region> --instance-type g6.xlarge \
  --user-data file://deploy/cloud/user-data.yaml --metadata-options HttpTokens=required \
  --block-device-mappings 'DeviceName=/dev/sda1,Ebs={VolumeSize=150,VolumeType=gp3,Encrypted=true}' ...
```

`HttpTokens=required` makes the instance metadata service IMDSv2-only; `first-boot.sh` reads the public address through IMDSv2. A CloudFormation launch stack is not built.
