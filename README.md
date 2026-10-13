# cyberops-ml
Research and development project for the CHPC 2026 Student Cluster Competition, exploring HPC-accelerated machine learning for vascular injury risk assessment from head trauma scans, with a focus on medical image analysis, GPU acceleration, performance benchmarking, and scalability.


# CHPC 2026 Student Cluster Competition
## HPC-Accelerated Machine Learning for Vascular Injury Risk Assessment

**Team:** CyberOps  
**Supervisor:** Otshepeng Mabuse  
**Project Duration:** 6 Weeks  
**Start Date:** 12 October 2026  
**Final Submission:** 29 November 2026  
**Status:** Planning & Research

---

## 1. Project Overview

Traumatic head injuries can result in serious complications, including damage to blood vessels in the brain. Identifying these injuries quickly is critical for appropriate medical intervention.

Medical imaging techniques such as Computed Tomography (CT), Computed Tomography Angiography (CTA), and Digital Subtraction Angiography (DSA) are commonly used to investigate these injuries.

However, analysing medical images can be computationally demanding, particularly when applying advanced machine learning techniques.

This project investigates how **High Performance Computing (HPC)** can accelerate machine learning workflows used for medical image analysis.

The objective is not simply to develop a machine learning model, but to investigate how computational resources, GPU acceleration, and parallel processing influence the performance and scalability of machine learning workloads.

### Research Question

> How can High Performance Computing infrastructure be leveraged to improve the speed, scalability, and accessibility of machine learning-based medical image analysis for vascular injury risk assessment?

### Project Objectives

1. Investigate existing research on vascular injuries, medical imaging, machine learning, and HPC.
2. Identify suitable publicly available medical imaging datasets.
3. Develop a reproducible data preprocessing pipeline.
4. Implement and evaluate a baseline machine learning model.
5. Deploy machine learning workloads on available computing infrastructure.
6. Investigate GPU acceleration and parallel computing.
7. Benchmark computational performance across different configurations.
8. Analyse findings and document recommendations.

> **Note:** This is an experimental research project, not a clinical diagnostic system. Developed models must not be used for patient diagnosis or treatment decisions.

---

## 2. Project Scope

The project consists of three primary components.

### A. Medical Image Analysis

Investigate medical imaging datasets and develop machine learning models capable of identifying relevant indicators associated with vascular injury risk, subject to dataset availability and suitability.

### B. High Performance Computing

Deploy machine learning workloads on available OpenStack and/or HPC infrastructure.

Investigate the computational advantages of CPUs, GPUs, and parallel processing.

### C. Performance Benchmarking

Measure and compare:

- Model training time
- Inference time
- CPU utilisation
- GPU utilisation
- Memory consumption
- Processing throughput
- Speedup and scalability
- Model evaluation metrics

The goal is to understand **how computing infrastructure affects machine learning performance**, while maintaining comparable experimental conditions.

---

## 3. Project Timeline & Milestones

**Duration:** 19 October – 29 November 2026

| Week | Dates | Focus | Key Deliverables |
|------|-------|-------|------------------|
| **Week 1** | 19–25 October | Literature Review, Dataset Investigation & Infrastructure Planning | Literature review matrix, dataset shortlist, preliminary resource requirements |
| **Week 2** | 26 Oct – 1 Nov | Dataset Selection, Preprocessing & Environment Setup | Approved dataset, configured development environment, preprocessing pipeline |
| **Week 3** | 2–8 November | Machine Learning Model Development | Functional baseline ML model, training scripts, initial evaluation results |
| **Week 4** | 9–15 November | HPC Deployment & GPU Acceleration | Working GPU/HPC deployment, initial CPU vs GPU performance measurements |
| **Week 5** | 16–22 November | Performance Benchmarking & Scalability | Benchmarking results, performance comparisons, graphs and preliminary analysis |
| **Week 6** | 23–29 November | Final Analysis, Documentation & Submission | Final technical report, source code, presentation and demonstration |

---

## 4. Weekly Deliverables

### Week 1: Research, Dataset Investigation & Infrastructure Planning

**Dates:** 19–25 October 2026  
**Deadline:** Sunday, 25 October 2026

#### Objectives

Develop an understanding of the research problem, investigate existing approaches, and establish the feasibility of the proposed project.

#### Research Areas

**1. Head Trauma and Vascular Injuries**
- Traumatic cerebrovascular injuries
- Medical imaging techniques (CT, CTA, DSA)
- Challenges associated with vascular injury detection

**2. Machine Learning for Medical Imaging**
- Convolutional Neural Networks (CNNs)
- Transfer learning
- Medical image classification and detection
- Model evaluation metrics

**3. Medical Imaging Datasets**
- Publicly available CT/CTA datasets
- Medical imaging formats (DICOM, NIfTI)
- Dataset annotations and labels
- Data preprocessing techniques

**4. HPC and GPU Computing**
- HPC architectures
- CPU vs GPU computing
- Parallel processing
- Distributed machine learning

**5. Performance Benchmarking**
- Training and inference performance
- GPU utilisation
- Scalability
- Speedup and efficiency

#### Deliverables

- [ ] Literature review matrix covering approximately 10–15 relevant research papers.
- [ ] Preliminary literature review summary.
- [ ] Shortlist of potentially suitable medical imaging datasets.
- [ ] Initial investigation into possible ML architectures.
- [ ] Preliminary OpenStack resource requirements.
- [ ] Identification of technical challenges and research gaps.

---

### Week 2: Dataset Selection, Preprocessing & Environment Setup

**Dates:** 26 October – 1 November 2026  
**Deadline:** Sunday, 1 November 2026

#### Objectives

Finalise the dataset selection, establish the development environment, and implement a reproducible preprocessing pipeline.

#### Tasks

**Dataset Investigation**

Evaluate candidate datasets based on:

- Dataset name and source
- Imaging modality
- Dataset size
- Number of scans/patients
- Available labels and annotations
- Licensing and access restrictions
- Suitability for the proposed ML task

**Infrastructure Planning**

Prepare a resource proposal covering:

| Resource | Requirements |
|----------|--------------|
| vCPU | Minimum and recommended CPU allocation |
| RAM | Minimum and recommended memory |
| GPU | GPU requirements and estimated VRAM |
| Storage | Raw data, processed data, checkpoints and results |
| Operating System | Preferred Linux distribution |
| Frameworks | Proposed ML libraries and dependencies |
| Networking | Connectivity and access requirements |

Students must justify their proposed resource requirements.

#### Deliverables

- [ ] Final dataset selection and justification.
- [ ] Approved OpenStack/HPC resource requirements.
- [ ] Configured development environment.
- [ ] Dataset exploration and preprocessing scripts.
- [ ] Training, validation and test datasets.
- [ ] Documentation of preprocessing decisions.

> **Decision Gate:** The supervisor must approve the dataset, ML task, and initial resource requirements before implementation proceeds.
>
> If a suitable vascular-injury dataset cannot be identified, the team must discuss alternative medical imaging tasks with the supervisor.

---

### Week 3: Machine Learning Model Development

**Dates:** 2–8 November 2026  
**Deadline:** Sunday, 8 November 2026

#### Objectives

Develop a functional baseline machine learning model using the selected dataset.

#### Tasks

- Select an appropriate baseline ML architecture.
- Implement model training and inference scripts.
- Train the model using the prepared dataset.
- Evaluate prediction performance.
- Record baseline training and inference times.
- Document model architecture and hyperparameters.
- Save model checkpoints and experimental results.

#### Deliverables

- [ ] Selected baseline ML architecture.
- [ ] Implemented training and inference scripts.
- [ ] Functional baseline model.
- [ ] Initial model evaluation results.
- [ ] Documented hyperparameters and model configuration.
- [ ] Baseline computational performance measurements.

> **Note:** The objective is a functional and reproducible baseline model, not necessarily a state-of-the-art medical AI system.

---

### Week 4: HPC Deployment & GPU Acceleration

**Dates:** 9–15 November 2026  
**Deadline:** Sunday, 15 November 2026

#### Objectives

Deploy the machine learning workload on available HPC/GPU infrastructure and establish initial performance comparisons.

#### Tasks

- Prepare the ML workload for deployment.
- Configure the GPU execution environment.
- Verify GPU availability and compatibility.
- Execute model training and inference on GPU resources.
- Investigate parallel processing opportunities.
- Record preliminary resource utilisation.
- Document deployment procedures.

#### Deliverables

- [ ] Working GPU/HPC deployment.
- [ ] Successful execution of ML training/inference workloads.
- [ ] Initial CPU vs GPU benchmarks.
- [ ] GPU utilisation and memory measurements.
- [ ] Reproducible deployment instructions.
- [ ] Documented technical challenges and solutions.

---

### Week 5: Performance Benchmarking & Scalability

**Dates:** 16–22 November 2026  
**Deadline:** Sunday, 22 November 2026

#### Objectives

Conduct controlled experiments to evaluate the computational performance and scalability of the ML workload.

#### Tasks

Compare suitable configurations, subject to available resources:

- CPU execution
- Single-GPU execution
- Multi-GPU execution, if available
- Additional compute configurations, where feasible

#### Performance Metrics

| Metric | Description |
|--------|-------------|
| Training Time | Total time required to train the model |
| Inference Latency | Time required to process an image |
| Throughput | Images processed per second |
| CPU Utilisation | CPU resource consumption |
| GPU Utilisation | GPU resource consumption |
| Memory Usage | RAM and GPU memory consumption |
| Speedup | Performance improvement relative to baseline |
| Scaling Efficiency | Effectiveness of additional compute resources |

Experiments should use consistent datasets, model configurations, and evaluation methods.

Repeat experiments where practical to improve reliability.

#### Deliverables

- [ ] Completed CPU and GPU benchmarking experiments.
- [ ] Training and inference performance comparisons.
- [ ] CPU/GPU utilisation and memory analysis.
- [ ] Throughput and speedup calculations.
- [ ] Multi-GPU/scalability experiments, if resources permit.
- [ ] Performance visualisations and preliminary findings.

---

### Week 6: Final Analysis, Documentation & Submission

**Dates:** 23–29 November 2026  
**Internal Review Deadline:** Friday, 27 November 2026  
**Final Submission Deadline:** Sunday, 29 November 2026

#### Objectives

Consolidate experimental results, analyse findings, finalise documentation, and prepare the project presentation.

#### Tasks

- Analyse experimental results.
- Identify performance improvements and limitations.
- Discuss computational bottlenecks.
- Evaluate the effectiveness of GPU/HPC acceleration.
- Document the methodology and experimental setup.
- Prepare the final technical report.
- Prepare a presentation and demonstration.
- Review and organise the source code repository.

#### Final Deliverables

- [ ] Final literature review.
- [ ] Completed preprocessing and ML pipelines.
- [ ] Final HPC benchmarking results.
- [ ] Analysis of performance improvements and limitations.
- [ ] Final technical report.
- [ ] Updated GitHub repository with documentation.
- [ ] Final presentation and demonstration.
- [ ] Submission of all required project deliverables.

---

## 5. Suggested Repository Structure

```text
scc-2026-hpc-ml-vascular-injury/
│
├── README.md
│
├── docs/
│   ├── literature-review/
│   ├── dataset-investigation/
│   ├── infrastructure/
│   ├── methodology/
│   └── final-report/
│
├── data/
│   └── README.md
│
├── notebooks/
│
├── src/
│   ├── preprocessing/
│   ├── models/
│   ├── training/
│   ├── inference/
│   └── evaluation/
│
├── benchmarks/
│   ├── cpu/
│   ├── gpu/
│   └── results/
│
├── infrastructure/
│   ├── containers/
│   ├── openstack/
│   └── hpc/
│
├── scripts/
│
├── tests/
│
├── requirements.txt
│
└── .gitignore
```

> **Important:** Do not commit medical imaging datasets, patient information, credentials, large model checkpoints, or other restricted files directly to Git.

---

## 6. Development & Collaboration Guidelines

### Branching Strategy

The `main` branch will contain reviewed and approved work.

Students should create feature branches for their contributions.

Example:

```bash
git checkout -b feature/dataset-preprocessing
```

Once work is complete:

1. Commit changes with descriptive messages.
2. Push the feature branch.
3. Open a Pull Request.
4. Request a review.
5. Merge after approval.

### Documentation

All significant technical decisions must be documented.

This includes:

- Dataset selection
- Model selection
- Infrastructure requirements
- Preprocessing decisions
- Experimental configurations
- Benchmarking methodology
- Technical challenges and resolutions

### Reproducibility

Experiments should be reproducible wherever possible.

Record:

- Dataset version
- Model architecture
- Framework versions
- Hyperparameters
- Hardware specifications
- Software environment
- Experiment configurations
- Results

---

## 7. Project Management & Communication

### Weekly Progress Meetings

The team will have a weekly progress meeting with the supervisor.

Each meeting should cover:

1. Work completed during the previous week.
2. Current progress against milestones.
3. Technical challenges or blockers.
4. Findings and decisions requiring discussion.
5. Tasks planned for the following week.

### Weekly Progress Updates

Each week, the team should provide a short progress update containing:

**Completed:** What was accomplished?

**In Progress:** What is currently being worked on?

**Blockers:** What challenges are preventing progress?

**Next Steps:** What will be completed next?

Students are expected to communicate blockers promptly rather than waiting until the next scheduled meeting.

---

## 8. Roles & Responsibilities

### Student Team — CyberOps

The student team is responsible for:

- Conducting the literature review.
- Investigating datasets.
- Proposing infrastructure requirements.
- Developing preprocessing pipelines.
- Implementing ML models.
- Deploying workloads.
- Conducting experiments.
- Analysing results.
- Maintaining the repository.
- Producing documentation and presentations.

### Project Supervisor — Otshepeng Mabuse

The supervisor will:

- Provide research and technical guidance.
- Review project scope and feasibility.
- Evaluate proposed infrastructure requirements.
- Facilitate access to available computing resources.
- Review technical approaches and experimental methodology.
- Provide feedback on project deliverables.
- Assist with technical challenges where appropriate.
- Monitor progress against agreed milestones.

---

## 9. Project Success Criteria

The project will be considered technically successful if the team can demonstrate:

1. A suitable medical imaging dataset has been identified and prepared.
2. A functional and reproducible ML pipeline has been developed.
3. The workload can execute on conventional computing resources.
4. The workload can execute on available HPC/GPU resources.
5. Computational performance has been measured and compared.
6. Experimental results have been analysed and documented.
7. The project can be demonstrated and its findings explained.

> **Important:** A positive speedup is not required for the research to be valuable. Identifying bottlenecks, limitations, or configurations where HPC offers little benefit is also a valid experimental finding.

---

## 10. Important Dates

| Milestone | Deadline |
|-----------|----------|
| M1: Research & Feasibility | 25 October 2026 |
| M2: Dataset & Environment Ready | 1 November 2026 |
| M3: Baseline ML Prototype | 8 November 2026 |
| M4: HPC Deployment | 15 November 2026 |
| M5: Benchmarking Complete | 22 November 2026 |
| M6: Internal Review | 27 November 2026 |
| **M7: Final Submission** | **29 November 2026** |

*These are proposed internal deadlines and may be adjusted in consultation with the supervisor. Official SCC competition deadlines take precedence.*

---

## 11. Final Note to the Team

This project is an opportunity to gain practical experience in machine learning, medical image processing, cloud infrastructure, GPU computing, and High Performance Computing.

The expectation is not that every team member begins as an expert in these areas, but that everyone takes ownership of their learning, contributes meaningfully, and demonstrates initiative throughout the project.

**The objective is not simply to produce working code, but to understand the problem, justify technical decisions, conduct meaningful experiments, and communicate findings supported by evidence.**

---

**CHPC 2026 Student Cluster Competition | Team CyberOps**
