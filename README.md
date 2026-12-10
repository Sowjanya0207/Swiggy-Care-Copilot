# Swiggy Care Copilot

AI-powered Customer Care Copilot using Machine Learning, NLP, RAG and AI Agents.

## Overview

Swiggy Care Copilot is an AI-powered customer support system designed to help manage customer care requests efficiently.

The project focuses on three major capabilities:

- Predicting the likelihood of an order resulting in a refund request.
- Classifying incoming customer support tickets into appropriate categories.
- Answering customer questions using a Retrieval-Augmented Generation (RAG) system based on support policies.

An AI agent coordinates these capabilities and uses appropriate tools to handle customer requests.

## Setup

### Prerequisites

- Python 3.15.3
- Git
- Visual Studio Code

### Install dependencies

```powershell
py -m pip install -r requirements.txt
```

## How to reproduce

Run the following commands from the repository root.

1. Install dependencies:

```powershell
py -m pip install -r requirements.txt
```

2. Generate the raw datasets:

```powershell
py src/generate_data.py
```

3. Run the data cleaning and feature engineering steps.

Commands for these steps will be added after implementation.

4. Run the remaining project components.

Commands will be added as Parts B–F are completed.

## Repository layout

```text
Swiggy-Care-Copilot/
│
├── README.md
├── requirements.txt
├── app.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
├── src/
│   ├── generate_data.py
│   ├── data.py
│   ├── features.py
│   ├── segments.py
│   ├── train.py
│   ├── predict.py
│   ├── text.py
│   ├── rag.py
│   ├── llm.py
│   ├── tools.py
│   ├── memory.py
│   └── agent.py
│
├── models/
├── prompts/
│   └── system_prompt.md
│
└── docs/
    ├── data_audit.md
    ├── eda_findings.md
    ├── modelling_report.md
    ├── text_report.md
    ├── rag_report.md
    ├── agent_report.md
    └── api_log.md
```

## Versions used

| Component | Version |
|---|---|
| Python | 3.15.3 |
| NumPy | 2.5.5 |
| Pandas | 3.1.2 |
