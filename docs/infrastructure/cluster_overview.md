# Cluster and platform overview

## OpenStack cluster (CPU benchmarks)

The cluster comprises three virtual machines in the CHPC OpenStack project `SCC.CyberOps`.

| Machine | vCPU | RAM | Role |
|---|---|---|---|
| headnode | 8 | 16 GB | Login and job scheduling |
| compute01 | 64 | 128 GB | CPU benchmarks |
| compute02 | 8 | 16 GB | Testing and smaller jobs |

The project quota is almost fully allocated (3 of 3 instances, 80 of 84 vCPU, 160 of 176 GB RAM, 400 of 500 GB of volume storage and one floating IP address), so additional nodes cannot be provisioned. None of the machines has a GPU.

To be completed by the member responsible for the cluster: CPU model (from `lscpu`), operating system and version, job scheduler and version, storage layout, and the method used to transfer the prepared datasets to the cluster.

## Platforms used for data preparation and GPU training

| Platform | Use |
|---|---|
| Kaggle notebooks | Reading the full RSNA 2019 Intracranial Hemorrhage Detection dataset in place; conversion of both datasets to the 2.5D format; private hosting of the prepared data |
| Google Colaboratory (NVIDIA Tesla T4) | GPU training and inference for all reported results |

GPU training was moved from Kaggle to Google Colaboratory because the Kaggle GPU queue was too long. The prepared data is retrieved from the Kaggle notebook outputs at the start of each Colaboratory session.

## Problems encountered

| Problem | Resolution |
|---|---|
| The first interactive RSNA conversion on Kaggle terminated during the DICOM header scan | Rerun as a committed notebook ("Save & Run All"), which continues independently of the browser session |
| Recent versions of the Kaggle command-line tool reject the legacy `kaggle.json` credential file on Colaboratory | Kaggle command-line tool pinned to version 2.0.2 |
| Colaboratory sessions reset frequently, removing uploaded credentials and data | Credentials re-uploaded and data pulled again at the start of each session; results saved to Google Drive |
| Cluster access not yet granted to all team members | Pending |
