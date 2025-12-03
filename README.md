# 🚀 Iris Classifier MLOps Pipeline

This repository implements a **Continuous Training (CT)** and **Model Versioning** pipeline for the classic Iris flower classification dataset.

The project demonstrates MLOps best practices by automating the entire model lifecycle, from code commit to model registration, ensuring **reproducibility** and **scalability**.

---

## ⚙️ MLOps Architecture

The system uses three core tools to manage the ML lifecycle:

| Tool | Purpose | MLOps Principle |
| :--- | :--- | :--- |
| **Git** | Code Versioning and Project Configuration. | **Continuous Integration (CI)** |
| **DVC (Data Version Control)** | Defines and automates the model's training pipeline (`dvc.yaml`). | **Continuous Training (CT)** |
| **MLflow** | **Experiment Tracking** (metrics, parameters) and **Model Registry** (artifact storage). | **Model Governance & Monitoring** |

The training process is triggered whenever the code (`src/train.py`) or data dependencies change, guaranteeing that the model is always trained on the latest definition. 

---

## 🛠️ Project Setup

### Prerequisites

* Python (3.8+)
* Git
* Command Line / Terminal access (Windows, Linux, or macOS)

### 1. Environment Setup

Clone the repository and create an isolated environment:

```bash
# 1. Clone the repository (if not already done)
# git clone [https://github.com/va2305/iris-mlops-pipeline]
cd iris-mlops-project

# 2. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate  # Windows: activate the environment

# 3. Install dependencies
# The requirements.txt file ensures we install compatible versions (e.g., NumPy < 2.0)
pip install -r requirements.txt