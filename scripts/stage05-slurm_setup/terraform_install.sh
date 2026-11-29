sudo yum update -y

# Install package to manage repository configurations
sudo yum install -y dnf-plugins-core

# Add the HashiCorp Repo
sudo dnf config-manager --add-repo https://rpm.releases.hashicorp.com/RHEL/hashicorp.repo

sudo dnf install -y terraform

mkdir terraform
cd terraform
vim providers.tf

You must specify a Terraform Provider

These can vary from MS Azure, AWS, Google, Kubernetes etc... We will be implementing an OpenStack provider as this is what is implemented on the Sebowa cloud platform. Add the following to the providers.tf file.

terraform {
  required_providers {
    openstack = {
      source = "terraform-provider-openstack/openstack"
      version = "1.46.0"
    }
  }
}

terraform init

