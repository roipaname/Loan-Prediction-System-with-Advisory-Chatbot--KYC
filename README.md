# LAPAS — Loan Approval Prediction & Advisory System

**An intelligent, machine learning-powered loan assessment and advisory platform combining predictive modelling, explainable AI, and retrieval-augmented generation (RAG) to support more informed, transparent, and evidence-based lending decisions.**

## Overview

LAPAS (Loan Approval Prediction & Advisory System) is an end-to-end AI-driven lending decision-support system designed to assist financial institutions with evaluating loan applications, understanding the factors influencing approval outcomes, and generating contextualised applicant assessment reports.

Traditional loan assessment processes can involve repetitive manual reviews, complex eligibility criteria, fragmented lending policies, and limited transparency into how individual applicant characteristics influence lending outcomes. LAPAS addresses these challenges by bringing predictive machine learning, explainability techniques, and document-grounded generative AI capabilities into a unified platform.

Rather than relying on a single predictive model, LAPAS implements and evaluates multiple classification algorithms, uses explainable AI to interpret individual predictions, and incorporates a Retrieval-Augmented Generation (RAG) pipeline powered by **Anthropic Claude** to produce applicant-specific advisory reports grounded in relevant lending policies and regulatory documentation.

The system is organised into three interconnected components:

1. **Loan Approval Prediction:** Machine learning models evaluate applicant information and estimate loan approval outcomes.
2. **AI-Powered Advisory and Explainability:** A Claude-powered RAG pipeline generates contextualised assessment reports, supported by applicant-level feature attribution.
3. **Information Retrieval Benchmarking:** A comparative evaluation of traditional keyword-based retrieval and semantic vector search investigates how lending-policy information can be retrieved effectively.

Together, these components demonstrate how predictive analytics, explainable machine learning, and generative AI can complement one another in a lending decision-support workflow.

## Core Features

### 1. Intelligent Loan Approval Prediction

The predictive modelling pipeline evaluates loan applications using structured applicant and financial information to estimate the likelihood of approval.

Four classification approaches are implemented and evaluated:

- **Random Forest:** An ensemble learning approach that combines multiple decision trees to capture nonlinear relationships and interactions between applicant features.
- **XGBoost:** A gradient-boosted decision-tree algorithm designed to deliver strong predictive performance through sequential optimisation.
- **Gaussian Naive Bayes:** A probabilistic classification algorithm that models feature distributions to estimate class probabilities.
- **Logistic Regression (From Scratch):** A custom implementation developed to demonstrate the underlying mathematics and optimisation principles of binary classification without relying on a prebuilt estimator.

Models are evaluated using classification performance metrics, with particular attention to ROC-AUC and their ability to distinguish between approved and rejected applications.

**Current best-performing model: XGBoost**

- ROC-AUC: **0.978**
- Model selection: Based on comparative evaluation of the implemented classifiers.

The predictive component provides the foundation for subsequent applicant-level interpretation and advisory generation.

### 2. Explainable AI and Applicant-Level Assessment

Predictive accuracy alone is insufficient for lending applications. Financial institutions and applicants also need meaningful insight into the factors contributing to an assessment outcome.

LAPAS incorporates **LIME (Local Interpretable Model-Agnostic Explanations)** to explain individual model predictions.

For an individual applicant, the explainability component identifies influential input features and illustrates how those features contribute to the model's prediction.

This provides a more interpretable view of the assessment process, helping users investigate:

- Which applicant characteristics influenced the prediction.
- Which factors contributed positively or negatively to the predicted outcome.
- Why two applicants with different financial profiles may receive different predictions.
- Which areas may warrant further review during a manual assessment.

The objective is to make model outputs more understandable and support informed human review rather than presenting predictions as unexplained decisions.

### 3. Claude-Powered Retrieval-Augmented Generation (RAG) Advisory Reports

LAPAS extends traditional loan prediction by incorporating a Retrieval-Augmented Generation pipeline powered by **Anthropic Claude**, accessed through the Hugging Face Inference API.

Rather than generating generic explanations based solely on model predictions, the advisory component retrieves relevant information from a knowledge base containing lending-policy and regulatory documentation.

The retrieved information is supplied as contextual evidence to Claude, which generates applicant-specific advisory reports using the available applicant information, model predictions, explainability outputs, and retrieved documentation.

The report-generation pipeline combines:

1. **Applicant Context:** Relevant applicant information and the associated prediction.
2. **Model Explainability:** Feature-level insights generated through LIME.
3. **Document Retrieval:** Relevant lending-policy and regulatory information retrieved from the knowledge base.
4. **Contextual Prompt Construction:** Retrieved evidence and applicant-specific information are organised into contextual input for the language model.
5. **Claude-Based Generation:** Claude interprets the supplied context and generates a structured, contextualised advisory report.

The resulting reports are designed to provide a more comprehensive explanation of an applicant's assessment, connecting predictive outputs with relevant lending documentation.

This approach helps bridge the gap between machine learning predictions and the contextual information that may be required during a lending review.

Using retrieval-augmented generation also helps ground generated responses in the available documentation rather than relying exclusively on the language model's pretrained knowledge.

### 4. Information Retrieval and Benchmarking

The quality of a RAG system depends significantly on its ability to retrieve relevant information from its underlying knowledge base.

LAPAS therefore includes a dedicated retrieval benchmarking component comparing two approaches.

**TF-IDF (Traditional Information Retrieval)**

A statistical text-retrieval approach that represents documents using term-frequency and inverse-document-frequency weighting. It provides a keyword-oriented baseline for retrieving relevant lending-policy information.

**Dense Semantic Retrieval**

A semantic retrieval approach using the `all-MiniLM-L6-v2` sentence-transformer model to generate dense vector representations of text.

The resulting embeddings are indexed and searched using ChromaDB, allowing semantically related content to be retrieved even when the wording differs from the original query.

The benchmarking component builds both retrieval stores and evaluates their retrieval behaviour, providing a foundation for understanding the trade-offs between lexical matching and semantic similarity in document-grounded AI applications.

## System Architecture

LAPAS follows a modular architecture that separates the user interface, API layer, predictive modelling, database operations, and AI advisory functionality.

At a high level, the application follows this workflow:

```text
                   USER
                     |
                     v
           STREAMLIT INTERFACE
                     |
                     v
              FASTAPI BACKEND
                     |
             +-------+-------+
             |               |
             v               v
       LOAN PREDICTION   APPLICANT DATA
             |               |
             v               |
        XGBOOST MODEL         |
             |               |
             +-------+-------+
                     |
                     v
              EXPLAINABILITY
                  (LIME)
                     |
                     v
             RAG ADVISORY PIPELINE
                     |
             +-------+-------+
             |               |
             v               v
       DOCUMENT RETRIEVAL  APPLICANT
             |             CONTEXT
             v               |
        TF-IDF / CHROMADB    |
             |               |
             +-------+-------+
                     |
                     v
              HUGGING FACE
             INFERENCE API
                     |
                     v
               ANTHROPIC
                 CLAUDE
                     |
                     v
             AI-GENERATED REPORT
                     |
                     v
           STREAMLIT INTERFACE

             POSTGRESQL
           PERSISTENT STORAGE
```

The architecture allows the predictive and generative AI components to operate as interconnected but logically separate stages of the assessment workflow.

## Technology Stack

| Component | Technologies |
|---|---|
| Programming Language | Python 3.10 |
| Backend API | FastAPI |
| Frontend | Streamlit |
| Database | PostgreSQL 14 |
| Machine Learning | Scikit-learn, XGBoost |
| Explainable AI | LIME |
| Large Language Model | Anthropic Claude |
| LLM Inference | Hugging Face Inference API |
| Embeddings | Sentence Transformers (`all-MiniLM-L6-v2`) |
| Vector Database | ChromaDB |
| Information Retrieval | TF-IDF |
| Environment Management | uv |

## Project Structure

```text
LAPAS/
├── backend/                 # FastAPI application and API endpoints
├── frontend/                # Streamlit user interface
├── database/                # Database operations and feature engineering
├── scripts/                 # Model training, retrieval and data scripts
├── data/
│   ├── raw/                 # Original datasets
│   └── processed/           # Engineered datasets
├── models/                  # Trained model artefacts
├── .env                     # Environment configuration
├── pyproject.toml           # Project dependencies and configuration
├── CLAUDE.md                # Architecture and development notes
└── README.md
```

## Getting Started

### Prerequisites

Before running LAPAS, ensure the following are installed:

- Python 3.10
- PostgreSQL 14
- uv package manager
- Hugging Face API token with access to the configured Claude inference model

### Environment Configuration

Create a `.env` file in the project root:

```env
DATABASE_URL=postgresql://username:password@localhost:5432/lapas
HF_API_TOKEN=your_huggingface_api_token
```

Configure the database connection and Hugging Face credentials using your local environment.

### Installation

Clone the repository:

```bash
git clone <repository-url>
cd LAPAS
```

Install the project dependencies:

```bash
uv pip install -e .
```

Ensure your PostgreSQL database is running and the configured database exists.

### Running the Application

Start the FastAPI backend:

```bash
.venv/bin/python -m uvicorn backend.main:app --reload --port 8000
```

In a separate terminal, start the Streamlit frontend:

```bash
.venv/bin/python -m streamlit run frontend/Home.py
```

The application will be accessible through the local Streamlit interface, while the FastAPI backend exposes the application's API functionality.

## Rebuilding the Project from Raw Data

The following commands reproduce the main data preparation, model training, retrieval benchmarking, database population, and reporting workflows.

**1. Feature Engineering**

Transforms the original dataset into a processed dataset suitable for model development.

```bash
.venv/bin/python -m database.feature_eng
```

**2. Model Training and Hyperparameter Tuning**

Trains the classification models and performs hyperparameter optimisation.

```bash
.venv/bin/python -m scripts.train_model --tune --tune-n-iter 30
```

**3. Retrieval Store Construction and Benchmarking**

Builds the TF-IDF and ChromaDB retrieval stores and executes the retrieval benchmarking workflow.

```bash
.venv/bin/python -m scripts.tfidf_chroma
```

**4. Database Population**

Resets and populates the application database with approximately 2,000 scored applicant records.

```bash
.venv/bin/python -m scripts.populate_db
```

**5. Research Figure Generation**

Generates the figures used to present and analyse the experimental results.

```bash
.venv/bin/python -m scripts.generate_paper_figures
```

## Design Philosophy

LAPAS is built around three fundamental principles:

- **Predictive Intelligence:** Use comparative machine learning approaches to identify patterns in historical loan application data.
- **Explainability and Transparency:** Provide interpretable insights into individual predictions instead of treating model outputs as black-box decisions.
- **Evidence-Grounded Generative AI:** Connect Claude-generated applicant assessments to retrieved lending-policy and regulatory documentation.

## Limitations and Responsible Use

LAPAS is designed as a loan assessment and decision-support prototype, not an autonomous loan approval engine.

Its predictions are based on patterns learned from the available training data and should not be interpreted as definitive financial or creditworthiness assessments.

Similarly, generated advisory reports depend on the quality and relevance of retrieved documentation, the applicant information supplied, and the language model's interpretation of that context.

In a production lending environment, additional considerations would include:

- Independent validation against representative real-world lending data.
- Fairness and bias assessments across relevant applicant groups.
- Regulatory and data-protection compliance.
- Human oversight of consequential lending decisions.
- Monitoring for model drift and changing lending conditions.
- Validation of generated reports against authoritative source documents.

The system demonstrates how machine learning, explainable AI, semantic information retrieval, and large language models can be integrated into a unified financial decision-support application.

## Project Documentation

For additional implementation details, architecture decisions, development notes, and environment-specific constraints, see [CLAUDE.md](CLAUDE.md).
