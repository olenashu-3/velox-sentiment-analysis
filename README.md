# Velox Foods – AI-Powered Customer Review Sentiment Analysis

**Comparative evaluation of five Large Language Models for Aspect-Based Sentiment Analysis (ABSA)**

This project evaluates five Large Language Models (LLMs) to identify customer sentiment across four restaurant-review aspects: **Food Quality, Service, Value and Ambiance**.

The objective was to identify an effective AI solution for analysing customer feedback at scale, balancing prediction accuracy, coverage, processing speed and API costs.

The experiment compares two locally hosted models with three cloud-based models, using human-labelled annotations as the evaluation benchmark.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Business Problem](#2-business-problem)
3. [Methodology](#3-methodology)
4. [Models and Technologies](#4-models-and-technologies)
5. [Model Evaluation and Results](#5-model-evaluation-and-results)
6. [Operational Performance](#6-operational-performance)
7. [Token Usage and Cost Analysis](#7-token-usage-and-cost-analysis)
8. [Final Recommendation](#8-final-recommendation)
9. [Repository Structure](#9-repository-structure)
10. [Getting Started](#10-getting-started)
11. [Limitations](#11-limitations)

---

## 1. Project Overview

Velox Foods required an approach to analyse customer reviews and extract actionable insights about different aspects of the restaurant experience.

I designed and implemented an experimental ABSA pipeline using five LLMs from three providers:

- **Ollama:** Llama 3.2 and Qwen3 4B (local inference).
- **Groq:** GPT-OSS 20B and GPT-OSS 120B (cloud API).
- **Anthropic:** Claude Haiku 5.5 (cloud API).

Each model processed the same sample of 50 restaurant reviews. Its predictions were evaluated against manually annotated human ground truth.

The project covers the complete analytical workflow:

- Preparing human-labelled ground truth.
- Implementing structured LLM-based sentiment analysis.
- Comparing local and cloud-based models.
- Evaluating prediction accuracy and coverage.
- Investigating shared prediction errors.
- Comparing processing time and scalability.
- Estimating API costs for a 50,000-review backlog.
- Making a data-driven model recommendation.

## 2. Business Problem

Customer reviews contain valuable information about food quality, service, pricing and the overall restaurant experience.

However, manually analysing large volumes of unstructured feedback is time-consuming and difficult to scale consistently.

Traditional sentiment analysis generally assigns one overall sentiment to an entire review. This can overlook situations where a customer expresses different opinions about different aspects of the same experience.

**Aspect-Based Sentiment Analysis (ABSA)** addresses this limitation by identifying sentiment separately for each relevant aspect.

For example, a review may describe excellent food, slow service and reasonable prices. ABSA allows these opinions to be represented separately rather than combining them into a single overall sentiment.

For Velox Foods, this approach could support:

- Identifying recurring customer complaints.
- Monitoring strengths and weaknesses across restaurant experience dimensions.
- Comparing customer sentiment across different aspects.
- Prioritising areas for operational improvement.
- Turning unstructured feedback into structured analytical data.

## 3. Methodology

### Dataset and ground truth

The experiment uses a sample of **50 restaurant reviews**.

Human annotations were prepared to serve as the reference benchmark for evaluating model predictions.

| Aspect | Human-labelled reviews |
|---|---:|
| Food Quality | 47 |
| Service | 40 |
| Value | 11 |
| Ambiance | 19 |
| Overall MEAN | 50 |

The number of human-labelled observations differs because not every review mentions every aspect.

### Sentiment scoring

Each individual aspect is assigned one of five discrete sentiment scores:

| Score | Interpretation |
|---:|---|
| -1.0 | Strong Negative |
| -0.5 | Negative |
| 0.0 | Neutral / Mixed |
| +0.5 | Positive |
| +1.0 | Strong Positive |

Two cases must be distinguished:

- **0.0:** The aspect is mentioned, but the sentiment is neutral or mixed.
- **NaN:** The aspect is not mentioned.

An unmentioned aspect is therefore not automatically treated as neutral.

### Overall MEAN calculation

The `MEAN` score is calculated separately from the four individual aspect scores:

```python
mean_score = (
    aspect_scores.fillna(0).sum(axis=1) / 4
)
```

Missing aspect scores are treated as zero, and the sum is divided by four for every review.

`MEAN` represents an overall score across the four aspects. It is not a fifth sentiment aspect.

### Model comparison

Each model was prompted to produce structured sentiment predictions and supporting text evidence.

The outputs were prepared for comparison with the human annotations.

The evaluation considered:

- Prediction accuracy.
- Variation in prediction errors.
- Availability of predictions for human-labelled aspects.
- Recurring errors across different models.
- Processing time and token consumption.

## 4. Models and Technologies

### Evaluated models

| Model | Provider | Execution |
|---|---|---|
| Llama 3.2 | Ollama | Local |
| Qwen3 4B | Ollama | Local |
| GPT-OSS 20B | Groq | Cloud API |
| GPT-OSS 120B | Groq | Cloud API |
| Claude Haiku 5.5 | Anthropic | Cloud API |

### Technology stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Jupyter Notebooks | Experiment implementation and analysis |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical calculations |
| Pydantic | Structured output schemas and validation |
| Ollama | Local LLM inference |
| Groq API | Cloud model inference |
| Anthropic API | Claude model inference |
| Matplotlib and Seaborn | Data visualisation |
| python-dotenv | Environment variable management |

No model fine-tuning was performed. The experiment evaluates prompted inference using the selected models and their recorded outputs.

## 5. Model Evaluation and Results

The evaluation compares model predictions with the human-labelled ground truth.

### Evaluation metrics

**Mean Absolute Error (MAE)** measures the average absolute difference between model predictions and human scores. Lower values indicate smaller prediction errors.

**Standard deviation of errors** indicates how much the absolute prediction errors vary.

**Prediction coverage** measures the proportion of available human-labelled aspect scores for which a model provides an evaluable prediction.

**Error analysis** identifies the largest errors and review/aspect combinations where multiple models disagree with human annotations.

### 5.1 Overall pooled aspect-level MAE

The final recommendation report compares models using pooled MAE across the available evaluated aspect-level predictions.

| Model | Pooled MAE | Evaluated aspect predictions |
|---|---:|---:|
| Claude Haiku 5.5 | **0.271** | 95 |
| Qwen3 4B | 0.278 | 98 |
| GPT-OSS 120B | 0.299 | 96 |
| GPT-OSS 20B | 0.362 | 38 |
| Llama 3.2 | 0.362 | 89 |

Claude Haiku 5.5 achieved the lowest pooled aspect-level MAE.

Its advantage over Qwen3 4B was relatively small, so prediction coverage and operational performance also matter when interpreting the result.

### 5.2 Overall MEAN MAE

Notebook 7 also evaluates the calculated overall `MEAN` score separately.

| Model | MEAN MAE |
|---|---:|
| Claude Haiku 5.5 | **0.136** |
| Qwen3 4B | 0.159 |
| GPT-OSS 120B | 0.171 |
| Llama 3.2 | 0.234 |
| GPT-OSS 20B | 0.296 |

These values are not directly interchangeable with the pooled aspect-level MAE above.

The pooled MAE aggregates evaluated individual aspect predictions. The MEAN MAE compares the separately calculated overall score for each review.

### 5.3 Aspect-level MAE

| Aspect | Llama 3.2 | Qwen3 4B | GPT-OSS 20B | GPT-OSS 120B | Claude Haiku 5.5 |
|---|---:|---:|---:|---:|---:|
| Food Quality | 0.417 | 0.282 | 0.262 | 0.272 | **0.234** |
| Service | 0.210 | **0.206** | 0.346 | 0.242 | 0.233 |
| Value | 0.500 | 0.500 | 1.000 | 0.500 | **0.375** |
| Ambiance | 0.556 | **0.385** | 0.750 | 0.467 | 0.433 |
| MEAN | 0.234 | 0.159 | 0.296 | 0.171 | **0.136** |

Key observations:

- Claude Haiku 5.5 achieved the lowest MAE for Food Quality and MEAN.
- Qwen3 4B achieved the lowest MAE for Service and Ambiance.
- Claude also had the lowest observed Value MAE, but the sample size for this aspect was extremely small.
- No single model performed best across every aspect.

### 5.4 Prediction coverage

| Aspect | Llama 3.2 | Qwen3 4B | GPT-OSS 20B | GPT-OSS 120B | Claude Haiku 5.5 |
|---|---:|---:|---:|---:|---:|
| Food Quality | 95.7% | 100% | 42.6% | 95.7% | 97.9% |
| Service | 77.5% | 85.0% | 32.5% | 82.5% | 75.0% |
| Value | 36.4% | 36.4% | 9.1% | 27.3% | 36.4% |
| Ambiance | 47.4% | 68.4% | 21.1% | 78.9% | 78.9% |

Key observations:

- Groq GPT-OSS 20B had substantially lower aspect-level coverage than the other models.
- Qwen3 4B achieved the highest Food Quality and Service coverage.
- Claude Haiku 5.5 and GPT-OSS 120B achieved the highest Ambiance coverage.
- Value coverage was low across all five models.

Value MAE results are based on only 1–4 evaluated predictions per model and should be interpreted very cautiously.

**Important:** MEAN coverage is 100% for every model because the overall score is calculated in Python for all reviews, treating missing aspect predictions as zero. This does not demonstrate that every model successfully extracted all four aspects.

### 5.5 Shared prediction errors

The error analysis identified several review/aspect combinations where all five models made errors against the human annotations.

Examples include:

- **Ambiance:** All five models predicted +0.5 for a review whose human score was -1.0.
- **Food Quality:** All five models made an error against a human score of +1.0. Four predicted negative sentiment, while Claude Haiku 5.5 predicted +0.5.
- **Service and Value:** All five models predicted -1.0 where the corresponding human scores were neutral (0.0).

These cases demonstrate recurring challenges in interpreting review context, aspect-specific sentiment and sentiment intensity.

## 6. Operational Performance

Operational performance was evaluated separately from sentiment accuracy.

Two timing measurements were retained:

1. **Provider-reported per-review duration:** Used to compare the distribution and median of individual review processing durations.
2. **Python-measured end-to-end batch duration:** Used to estimate the time required to process a larger review backlog.

### 6.1 Median processing duration

| Model | Median duration |
|---|---:|
| Llama 3.2 | 2.03 seconds |
| Qwen3 4B | 111.35 seconds |
| GPT-OSS 20B | 1.18 seconds |
| GPT-OSS 120B | **1.08 seconds** |
| Claude Haiku 5.5 | 1.70 seconds |

GPT-OSS 120B recorded the lowest median duration, closely followed by GPT-OSS 20B.

Qwen3 4B was considerably slower than the other four models.

### 6.2 End-to-end batch execution

Python-measured execution times for the 50-review experiment were:

| Model | Total execution time |
|---|---:|
| Llama 3.2 | 109.77 seconds |
| Qwen3 4B | 6,218.95 seconds |
| GPT-OSS 20B | 710.18 seconds |
| GPT-OSS 120B | 255.07 seconds |
| Claude Haiku 5.5 | **102.10 seconds** |

Claude Haiku 5.5 completed the 50-review batch in the shortest recorded end-to-end time.

### 6.3 Backlog projection: 50,000 reviews

The projected processing times are calculated by extrapolating the measured 50-review Python execution times linearly.

| Model | Projected processing time | Approximate days |
|---|---:|---:|
| Claude Haiku 5.5 | **28.36 hours** | 1.18 |
| Llama 3.2 | 30.49 hours | 1.27 |
| GPT-OSS 120B | 70.85 hours | 2.95 |
| GPT-OSS 20B | 197.27 hours | 8.22 |
| Qwen3 4B | 1,727.49 hours | 71.98 |

These estimates assume linear scaling and are not guaranteed production execution times. Actual processing may vary due to hardware availability, API rate limits, retries, waiting time, batch configuration and other operational overhead.

### Processing-time visualisations

The following charts are available in the repository:

- [Processing Time Comparison – All Models (SVG)](results/velox_models_processing_time_comparison.svg)
- [Processing Time Comparison – Additional View (SVG)](results/velox_models_processing_time_comparison_2.svg)
- [Processing Time Comparison – Four Faster Models (SVG)](results/velox_models_processing_time_4faster_models.svg)

## 7. Token Usage and Cost Analysis

Token consumption was recorded for each model during the 50-review experiment.

### 7.1 Actual token usage

| Model | Input tokens | Output tokens | Total tokens |
|---|---:|---:|---:|
| Llama 3.2 | 28,437 | 5,482 | 33,919 |
| Qwen3 4B | 27,954 | 176,459 | 204,413 |
| GPT-OSS 20B | 34,299 | 55,130 | 89,429 |
| GPT-OSS 120B | 34,299 | 24,824 | 59,123 |
| Claude Haiku 5.5 | 50,109 | 8,389 | 58,498 |

The token figures are actual recorded usage from the 50-review experiment.

The complete exported summary is available here:

[Exact Token Usage – 50 Reviews (CSV)](results/velox_models_exact_token_usage_50_reviews.csv)

### 7.2 Estimated API costs for 50,000 reviews

Cloud API costs are calculated by extrapolating average input and output token consumption per review to 50,000 reviews.

| Model | Estimated input cost | Estimated output cost | Total estimated API cost |
|---|---:|---:|---:|
| Claude Haiku 5.5 | $5.01 | $4.19 | **$9.21** |
| GPT-OSS 20B | $2.57 | $16.54 | $19.11 |
| GPT-OSS 120B | $5.14 | $14.89 | $20.04 |
| Llama 3.2 | $0.00 | $0.00 | $0.00 |
| Qwen3 4B | $0.00 | $0.00 | $0.00 |

The local Ollama models have no API usage charges in this comparison. Hardware, electricity and other local infrastructure costs are excluded.

The cloud-model estimates use the provider pricing assumptions recorded in the operational analysis. Actual costs may vary with token consumption, pricing changes and API usage conditions.

### Performance metadata summary

[Model Performance Metadata Summary – CSV](results/velox_models_performance_metadata_summary.csv)

## 8. Final Recommendation

### Recommended model: Claude Haiku 5.5

The final project recommendation is to approve a **$10 API budget** for processing Velox Foods' 50,000-review backlog using Claude Haiku 5.5.

The recommendation is based on the combined experimental evidence:

- **Accuracy:** Lowest pooled aspect-level MAE (0.271), based on 95 evaluated aspect predictions.
- **Overall MEAN:** Lowest MEAN MAE (0.136) among the five evaluated models.
- **Processing speed:** Fastest observed end-to-end execution time for the 50-review experiment (102.10 seconds).
- **Scalability:** Estimated 28.36 hours to process 50,000 reviews under the linear projection.
- **Cost:** Approximately $9.20–$9.21 in estimated API usage costs for 50,000 reviews.

Claude's accuracy advantage over Qwen3 4B is relatively small, and Qwen performed better on Service and Ambiance individually. The recommendation therefore does not imply that Claude is best for every aspect.

However, Claude demonstrated the strongest overall combination of accuracy, processing speed and estimated API cost in this experiment.

The proposed $10 budget provides a small allowance above the estimated API expenditure.

The recommendation is to monitor actual API expenditure, processing time and prediction quality during full-scale processing, while retaining human validation for uncertain or ambiguous predictions.

## 9. Repository Structure

The repository is organised into notebooks, data and results directories.

```text
velox-sentiment-analysis/
│
├── README.md
├── environment.yml
├── .gitignore
│
├── data/
│   ├── ground_truth/
│   └── model_outputs/
│
├── notebooks/
│   ├── 1_ground_truth_velox.ipynb
│   ├── 2_ollama_llama3_2_reviews_velox.ipynb
│   ├── 3_ollama_qwen3:4b_reviews_velox.ipynb
│   ├── 4_groq_openai:gpt-oss-20b_reviews_velox.ipynb
│   ├── 5_groq_openai:gpt-oss-120b_reviews_velox.ipynb
│   ├── 6_anthropic_claude_haiku_5_5_reviews_velox.ipynb
│   ├── 7_accuracy_metrics_velox.ipynb
│   └── 8_operational_metrics_velox.ipynb
│
└── results/
    ├── velox_models_exact_token_usage_50_reviews.csv
    ├── velox_models_performance_metadata_summary.csv
    ├── velox_models_processing_time_4faster_models.svg
    ├── velox_models_processing_time_comparison.svg
    └── velox_models_processing_time_comparison_2.svg
```

### Notebook navigation

| Notebook | Description |
|---|---|
| [01 – Ground Truth](notebooks/1_ground_truth_velox.ipynb) | Prepares the human-labelled review dataset and ground truth. |
| [02 – Ollama: Llama 3.2](notebooks/2_ollama_llama3_2_reviews_velox.ipynb) | Implements local sentiment analysis using Llama 3.2. |
| [03 – Ollama: Qwen3 4B](notebooks/3_ollama_qwen3:4b_reviews_velox.ipynb) | Implements local sentiment analysis using Qwen3 4B. |
| [04 – Groq: GPT-OSS 20B](notebooks/4_groq_openai:gpt-oss-20b_reviews_velox.ipynb) | Implements cloud sentiment analysis using Groq's GPT-OSS 20B. |
| [05 – Groq: GPT-OSS 120B](notebooks/5_groq_openai:gpt-oss-120b_reviews_velox.ipynb) | Implements cloud sentiment analysis using Groq's GPT-OSS 120B. |
| [06 – Anthropic: Claude Haiku 5.5](notebooks/6_anthropic_claude_haiku_5_5_reviews_velox.ipynb) | Implements cloud sentiment analysis using Claude Haiku 5.5. |
| [07 – Accuracy Metrics](notebooks/7_accuracy_metrics_velox.ipynb) | Evaluates model accuracy, coverage and shared prediction errors. |
| [08 – Operational Metrics](notebooks/8_operational_metrics_velox.ipynb) | Compares processing time, backlog projections, token usage and estimated costs. |

## 10. Getting Started

### Prerequisites

- Python environment managed with Conda.
- Jupyter Notebook support or Visual Studio Code with the Jupyter extension.
- Ollama installed locally for the local-model notebooks.
- API access to Groq and Anthropic for the corresponding cloud-model notebooks.

### 1. Clone the repository

```bash
git clone https://github.com/olenashu-3/velox-sentiment-analysis.git
cd velox-sentiment-analysis
```

### 2. Create the Conda environment

```bash
conda env create -f environment.yml
conda activate velox-sentiment-env
```

Install additional packages required by the Anthropic notebook and structured output schemas, if they are not already included in the environment:

```bash
pip install anthropic pydantic
```

### 3. Configure API credentials

Create a local `.env` file in the project root and add the required credentials:

```text
Groq_API_Key=your_groq_api_key
ANTHROPIC_API_KEY=your_anthropic_api_key
```

Replace the placeholder values with your own API keys.

**Never commit `.env` or expose API credentials in notebooks, code or outputs.**

### 4. Run the notebooks

Open the `notebooks/` directory in Jupyter or Visual Studio Code.

For the complete workflow, follow the notebook sequence from 1 to 8.

The first six notebooks contain the ground-truth preparation and model inference experiments. The final two notebooks perform evaluation and operational analysis using the saved outputs.

The local-model notebooks require the relevant Ollama models to be installed. The Groq and Anthropic notebooks require valid API credentials and access to the corresponding services.

Notebooks 7 and 8 use previously generated datasets and model-output CSV files; they do not need to rerun model inference when those files are available.

## 11. Limitations

The results should be interpreted in the context of the experimental design.

- **Small evaluation sample:** The comparison uses 50 reviews and may not represent the full diversity of customer feedback.
- **Uneven aspect representation:** The number of human-labelled examples varies considerably across aspects.
- **Limited Value observations:** Only 11 reviews have human-labelled Value scores, resulting in just 1–4 evaluated predictions per model.
- **Prediction coverage:** Missing model predictions affect the number of available evaluation pairs. Coverage should be interpreted alongside MAE and the underlying review content.
- **Shared errors:** Multiple models can make similar mistakes, particularly when interpreting mixed sentiment, context and aspect-specific opinions.
- **Estimated scalability:** The 50,000-review processing times are linear projections from the 50-review experiment, not guaranteed execution times.
- **Estimated API costs:** Cost projections depend on observed token usage and the pricing assumptions used in the experiment.
- **Hardware and infrastructure:** Local hardware and electricity costs are not included in the API cost comparison.

Further validation on a larger and more diverse review dataset would be necessary before making a production deployment decision.

---

## Conclusion

This project demonstrates how different LLM providers and execution environments can be evaluated for a practical business use case.

By combining human-labelled ground truth, structured sentiment extraction, quantitative evaluation, error analysis and operational cost modelling, the experiment provides an evidence-based comparison of five models.

Claude Haiku 5.5 was selected as the recommended option based on its overall balance of accuracy, processing speed and estimated API cost, with a proposed $10 budget for the 50,000-review scenario.