# Face-Structure-Aware DeepFake Localization

Built by team **Web Warriors** during the Monsoon Semester 2026–27 as part of the **DSL501 — Machine Learning** coursework under [Dr. Rajesh Kumar Mundotiya](https://www.iitbhilai.ac.in/index.php?pid=rmundotiya), Assistant Professor, Department of Computer Science and Engineering, IIT Bhilai.

**Contributors:** [Rajnish Saini](https://www.linkedin.com/in/rajnish-saini) · [Shubham Kumar Jha](https://www.linkedin.com/in/shubham-jha-103366290) · [Sikharam Satya Sri Harsha Phani](https://www.linkedin.com/in/sikharam-satya-sri-harsha-phani-a68a60408)

**Repository:** https://github.com/rajnish326/fakeshield-deepfake-localization  
**Based on:** [zhipeixu/FakeShield](https://github.com/zhipeixu/FakeShield) ([arXiv:2410.02761](https://arxiv.org/abs/2410.02761))

---

## 1. Repository Structure

```text
.
├── reports/                             # All 3-phase submissions, PPTs, sources & report data
│   ├── sop/                             # Phase 1: Project Proposal (PDF, LaTeX source, DrawIO diagrams)
│   ├── phase2/                          # Phase 2: Baseline presentation, task notes & 20-image sample dataset
│   └── phase3/                          # Phase 3: Final report PDF, 5-slide PPTX, extracted LaTeX source & pilot visualization notebook
│       ├── report_source/               # main_v2.tex, main_v2.bbl, ref.bib, F_FAP0_00000-1.png
│       └── pilot_visualization/         # analysis.ipynb + pilot_images/, baseline_masks/, alpha_0.75_masks/, ground_truth_masks/, comparison/
│
├── webwarriors/                         # All Team Web Warriors code, experiments, smoke tests & Dockerfiles
│   ├── baseline/                        # Phase 2 baseline scripts (run.sh, demo/, script/, results/metric/, patches/, extra_ssh_scripts/, smoke_tests/)
│   ├── phase3/                          # Phase 3 facial-prior code, DFFD_Extractor/ & full evaluation results/
│   └── docker/                          # Custom Dockerfiles (fakeshield, dffd_extractor, dffd_runtime) & DOCKER_NOTES.md
│
├── DTE-FDM/  MFLM/  assets/  playground/  scripts/  weight/
│                                        # Base FakeShield framework files required to run the pipeline (large checkpoints gitignored)
├── LICENSE
├── requirements.txt
└── README.md
```

---

## 2. Project Overview

This project builds on [FakeShield](https://github.com/zhipeixu/FakeShield), an explainable framework for image-forgery detection and localization.

FakeShield combines multimodal explanations with image-level detection and pixel-level localization. Although detection performance is strong, accurately identifying the manipulated pixels remains challenging.

Our project investigates whether facial structure can provide useful spatial guidance for the localization stage.

The main idea is to create a soft facial prior from face metadata and facial regions mentioned in the model's explanation, then use this prior to refine the localization logits.

**Project focus:** improving MFLM pixel-level localization, rather than changing the image-level detection component.

## 3. Objectives

- Study the localization behaviour of the original FakeShield pipeline.
- Use facial landmarks and face information as spatial guidance.
- Extract facial-region cues from the model's explanation.
- Apply a prior to the original localization logits at inference time.
- Compare the refined masks with the baseline masks using paired metrics.
- Identify limitations and directions for further improvement.

## 4. Existing FakeShield Pipeline

The original FakeShield framework includes the following components:

1. **DTG:** generates textual descriptions and guidance.
2. **DTE-FDM:** performs forgery detection and produces explanations.
3. **MFLM:** generates pixel-level localization predictions.
4. **SAM:** supports mask generation/refinement in the original framework.

For details about the original architecture, checkpoints, and setup, refer to the [official FakeShield repository](https://github.com/zhipeixu/FakeShield) and the [research paper](https://arxiv.org/abs/2410.02761).

## 5. Proposed Method

Our extension adds a facial spatial prior to the MFLM localization output.

### 5.1 Prior Generation

The prior is generated using available face information, including the face bounding box and five facial landmarks.

The explanation text is also checked for facial-region cues. When region-related terms are found, they help guide the spatial prior.

A Gaussian-style spatial map is used to create a soft prior. A broader face-based fallback is used when specific facial-region cues are absent.

### 5.2 Logit Refinement

Let:

- `z(x,y)` be the original MFLM localization logit.
- `P(x,y)` be the facial spatial prior.
- `alpha` be the prior-strength parameter.

The refined logit is:

$$
z'(x,y) = z(x,y) + \alpha(2P(x,y) - 1)
$$

The adjusted logits are then used to obtain the refined localization prediction.

This operation is performed during inference. The reported experiment does **not** fine-tune the original model weights.

### 5.3 Processing Workflow

1. Provide an image to the FakeShield pipeline.
2. Run the detection and explanation component.
3. Obtain the MFLM localization logits.
4. Read the available face metadata.
5. Identify facial-region cues in the explanation.
6. Generate the soft facial prior.
7. Adjust the original localization logits.
8. Generate the refined mask.
9. Evaluate the baseline and refined masks against the ground truth.

## 6. Dataset and Experimental Setup

The experiments use the FaceApp portion of the DFFD data prepared for this project.

The DTE-FDM and MFLM components were run in separate Docker environments. See [webwarriors/docker/DOCKER_NOTES.md](webwarriors/docker/DOCKER_NOTES.md) for custom Dockerfiles and build notes.

The full paired evaluation contains **6,248 images** for which both baseline and refined predictions were available.

A further 61 images were skipped by MFLM after DTE-FDM classified them as not tampered. These images are not part of the paired localization comparison.

The original model checkpoints and full datasets are excluded via `.gitignore`. Obtain them from their official sources and follow the setup instructions provided by FakeShield.

## 7. Evaluation Metrics

We compare the baseline localization masks with the masks produced after facial-prior refinement:

- **Mean Intersection over Union (IoU):** measures the overlap between the predicted manipulated region and the ground-truth mask.
- **Mean Pixel F1:** measures pixel-level precision and recall through the F1 score.

Both metrics are calculated on the same paired set of 6,248 images.

## 8. Results

### 8.1 Aggregate Results

| Metric | Baseline | Facial-prior refinement |
| --- | ---: | ---: |
| Mean IoU | 0.140032 | 0.139441 |
| Mean Pixel F1 | 0.219012 | 0.218175 |

### 8.2 Per-image Comparison

Across the paired evaluation:

- 3,637 images improved.
- 2,380 images declined.
- 231 images remained unchanged.

### 8.3 Interpretation

Although more individual images improved than declined, the aggregate mean IoU and mean Pixel F1 both decreased slightly.

Therefore, the current facial-prior refinement does **not** demonstrate an overall improvement over the baseline localization results.

The result suggests that a facial prior can help some images, but the current prior-generation and logit-adjustment strategy is not reliable enough to improve the aggregate metrics.

## 9. Limitations

- Facial-region cues depend on the wording of the generated explanation.
- Broad fallback priors may include pixels unrelated to manipulation.
- A facial prior may not be useful when manipulation occurs outside the regions emphasized by the prior.
- The prior strength can affect the final mask and requires careful validation.
- The current method applies a fixed inference-time adjustment rather than learning how the prior should influence localization.
- The reported experiment does not include fine-tuning of MFLM.

## 10. Future Work

- Improve the extraction of facial-region cues from explanations.
- Evaluate different prior-generation strategies.
- Tune the prior strength using a separate validation set.
- Investigate adaptive weighting instead of a fixed prior strength.
- Study cases where the prior improves or harms localization.
- Explore learned spatial priors and model fine-tuning in future work.

## 11. References

1. Z. Xu, X. Zhang, R. Li, Z. Tang, Q. Huang, and J. Zhang, “FakeShield: Explainable Image Forgery Detection and Localization via Multi-modal Large Language Models,” *International Conference on Learning Representations (ICLR)*, 2025.
   - Paper: https://arxiv.org/abs/2410.02761
   - Code: https://github.com/zhipeixu/FakeShield
2. A. Kirillov et al., “Segment Anything,” *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*, 2023.
   - Paper: https://arxiv.org/abs/2304.02643
3. X. Dang et al., “On the Detection of Digital Face Manipulation,” *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops (CVPRW)*, 2020.
   - Dataset/resource page: https://cse.buffalo.edu/~siweilyu/

---

**Note:** This project is an experimental extension of FakeShield. The current evaluation reports a small decrease in aggregate localization metrics after facial-prior refinement.
