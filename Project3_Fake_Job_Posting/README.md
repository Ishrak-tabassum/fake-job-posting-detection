# Fake Job Posting Detection - AIG130 Project 3

## Overview
A binary classifier that flags potentially fraudulent job postings using structured posting attributes and semantic text embeddings from the Hugging Face model `sentence-transformers/all-MiniLM-L6-v2`. FLAML selects a tabular classifier. MLflow tracks experiments and model artifacts; a validation-set threshold is selected before one-time test evaluation.

## Run
1. Create `AIG130_Project3_Fake_job_posting_detection/data/`.
2. Place `fake_job_postings.csv` in that folder (the dataset is not included in this repository).
3. Install dependencies: `pip install -r requirements.txt`.
4. Open and run `Project3_Fake_Job_Posting.ipynb` from top to bottom.

## GitHub automation
- CI: `.github/workflows/ci.yml` runs tests and notebook syntax validation on pushes and pull requests to `main`.
- CD: `.github/workflows/cd-release.yml` builds and publishes a ZIP bundle when a `v*` tag is pushed.

## Limitations
The release workflow packages the project; it does not deploy a live inference service. A hosting provider and its credentials must be configured before enabling cloud endpoint deployment. Model outputs are decision support only and should be reviewed by a human.
