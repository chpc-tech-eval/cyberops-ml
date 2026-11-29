# Dataset selection

## Objective of the search

The project concerns vascular injury following head trauma. The ideal dataset would therefore contain CT angiography of trauma patients with annotated vascular injuries, and the search was directed first at data of this kind.

## Search strategy

Academic databases (ScienceDirect, PubMed, Google Scholar and SpringerLink) and dataset repositories (Kaggle, Zenodo and PhysioNet) were consulted. The search terms, drawn from the literature review, included:

- `"head CT dataset" AND annotations`
- `"CTA dataset" AND vessel`
- `"Circle of Willis" AND segmentation`
- ISLES; RSNA AND aneurysm; CQ500

## Findings

Imaging of trauma patients with annotated vascular injuries exists, but it is held by hospitals and was not accessible to the team, since obtaining patient data directly from clinical institutions was not feasible on grounds of patient privacy and clinical access. Among the datasets that were accessible, each contained either vessel annotations or a trauma cohort, but none contained both.

The evidence therefore supported the adoption of a **proxy task**: a closely related clinical problem for which labelled data is openly available and which places comparable computational demands on the pipeline. Intracranial haemorrhage detection on non-contrast head CT was chosen for this purpose, as haemorrhage is a common finding after head trauma.

## Evolution of the dataset plan

1. **Initial plan (Week 1).** The Ischemic Stroke Lesion Segmentation Challenge 2024 (ISLES 2024) was proposed as the primary dataset, since it provides CT angiography and appeared to be the closest accessible match to vascular injury. An RSNA dataset and CQ500 were identified as candidate secondary datasets.
2. **Data access (Week 2).** The datasets proved too large to download in full (RSNA 2019 Intracranial Hemorrhage Detection alone is approximately 459 GB). On the supervisor's advice, cloud notebook environments (Kaggle, Google Colaboratory and Jupyter Notebook) were used to read the data in place and to extract representative samples. At the supervisor's request, scans and haemorrhage masks were inspected in 3D Slicer to confirm an understanding of the data.
3. **Revision (Week 3).** It became apparent that the three candidate datasets represented different conditions (ischaemic stroke, intracranial aneurysm and intracranial haemorrhage), and that the RSNA dataset first selected was the RSNA 2025 Intracranial Aneurysm Detection dataset rather than RSNA 2019 Intracranial Hemorrhage Detection. Training a single model across three conditions would have made the task definition, the labels and the results difficult to compare.

## Final selection

The evidence supported restricting the study to a single condition, intracranial haemorrhage, for which the most usable data was accessible:

- **Primary dataset: RSNA 2019 Intracranial Hemorrhage Detection.** It is large, well documented and labelled at slice level by radiologists.
- **Secondary dataset: Seg-CQ500, supplemented with PhysioNet CT-ICH.** Seg-CQ500 is an independently collected source with expert three-dimensional haemorrhage annotations and was straightforward to obtain and process. Because it consists almost entirely of patients with haemorrhage, PhysioNet CT-ICH was added as a source of scans without haemorrhage.

ISLES 2024 and the RSNA 2025 Intracranial Aneurysm Detection dataset were discontinued. The final selection was approved by the supervisor.

## Limitation

The models are trained to detect haemorrhage rather than vascular injury. The findings therefore apply directly to the proxy task and to computational performance, and can inform vascular injury detection only indirectly.
