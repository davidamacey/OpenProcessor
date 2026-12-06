# AWS

No AWS account is set up, so no AMI, bucket or stack exists. What works today is the plain route: launch a GPU instance (a `g4dn`, `g5`, `g6` or `g6e` size) from an AWS Deep Learning Base GPU AMI for Ubuntu 24.04, which already carries the NVIDIA driver (first boot installs Docker and the NVIDIA Container Toolkit, not the driver) with `../user-data.yaml` as its user data, and open only port 5184 (and 22 from your address) in its security group.

```bash
aws ec2 run-instances --image-id <Deep Learning Base GPU AMI, Ubuntu 24.04, of your region> --instance-type g6.xlarge \
  --user-data file://deploy/cloud/user-data.yaml --metadata-options HttpTokens=required \
  --block-device-mappings 'DeviceName=/dev/sda1,Ebs={VolumeSize=150,VolumeType=gp3,Encrypted=true}' ...
```

`HttpTokens=required` makes the instance metadata service IMDSv2-only; `first-boot.sh` already reads the public address through IMDSv2. The CloudFormation launch-stack template, the Packer AMI (with the Trivy `rootfs` provisioner) and the AWS Marketplace listing wait for the AWS account (questions 5 and 9).
