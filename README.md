# LLM Correctness Evaluator

This project implements a correctness evaluation methodology for Large Language Model (LLM) responses, using the LlamaIndex approach with GPT-4o-mini as the evaluator.

## 📋 Overview

The system evaluates the quality of different LLM responses by comparing them against ground-truth reference answers, calculating correctness metrics using LlamaIndex's `CorrectnessEvaluator` methodology.

## 🏗️ Project Structure

```
correctness_evaluator/
├── data/
│   ├── llm_response_data/          # LLM response data (CSV files)
│   │   ├── GPT4omini_ground-truth.csv
│   │   ├── GPT3-5turbo_COM-RAG_COM-PE.csv
│   │   ├── GPT3-5turbo_COM-RAG_SEM-PE.csv
│   │   ├── GPT3-5turbo_SEM-RAG_COM-PE.csv
│   │   ├── Qwen-2.5-14B.csv
│   │   └── Gemma-3-12B.csv
│   └── questions.csv               # Original questions/prompts
├── scripts/
│   └── evaluate_correctness.py     # Main evaluation script
├── results/
│   ├── correctness_evaluation_results.xlsx  # Detailed results
│   └── correctness_summary.csv     # Summary results
├── .env.example                    # Configuration example
└── environment.yml                 # Conda environment
```

## 🚀 How to Use

### 1. Environment Setup

```bash
# Clone the repository
git clone <repo-url>
cd correctness_evaluator

# Create conda environment
conda env create -f environment.yml
conda activate correctness_evaluator

# Configure OpenAI API key
cp .env.example .env
# Edit .env and add your OpenAI API key
```

### 2. Data Preparation

Data should be structured as follows:

**LLM Response Data** (`data/llm_response_data/*.csv`):
- `Pergunta`: Question number/ID
- `Resposta`: Model response

**Questions Data** (`data/questions.csv`):
- `Pergunta`: Question number/ID
- `Prompt base + Pergunta`: Original question/prompt text

**Important:** The ground-truth file must contain "ground-truth" in the filename.

### 3. Running the Evaluation

```bash
conda activate correctness_evaluator
python scripts/evaluate_correctness.py
```

The script will:
- Load all CSV files from `data/llm_response_data/`
- Load original questions from `data/questions.csv`
- Identify the ground-truth data automatically
- Execute correctness evaluation using GPT-4o-mini with original question context
- Generate detailed reports with individual feedback

## 📊 Results

Results are saved in two formats:

1. **Detailed Excel** (`results/correctness_evaluation_results.xlsx`):
   - "Summary" sheet with consolidated metrics
   - Individual sheets for each model with detailed feedback

2. **Summary CSV** (`results/correctness_summary.csv`):
   - Model ranking by correctness rate

### Calculated Metrics

- **Correctness Rate**: Pass rate (0-1)
- **Average Score**: Average score (0-5)
- **Total Questions**: Total number of questions
- **Passing Questions**: Number of approved questions

## 🏆 Latest Test Results

Based on evaluation of TRL (Technology Readiness Level) assessment responses:

| Model                              | Correctness Rate | Average Score |
|------------------------------------|-----------------:|--------------:|
| GPT 3.5 turbo (COM RAG, COM PE)   |            100.0% |         5.000 |
| Qwen 2.5 14B                      |             75.0% |         3.750 |
| GPT 3.5 turbo (COM RAG, SEM PE)   |             62.5% |         3.750 |
| Gemma 3 12B                       |             50.0% |         3.500 |
| GPT 3.5 turbo (SEM RAG, COM PE)   |             50.0% |         3.375 |

### 🔍 Key Findings

- **RAG had significant impact**: Models WITH RAG outperformed those WITHOUT RAG
- **Prompt Engineering is crucial**: WITH PE performed better than WITHOUT PE
- **Qwen-2.5-14B** showed excellent performance, ranking 2nd overall
- **Gemma-3-12B** had moderate performance

## 🛠️ Methodology

### Correctness Evaluation

Based on LlamaIndex's `CorrectnessEvaluator`:

1. **Automatic Comparison**: GPT-4o-mini compares model response vs. ground-truth
2. **Numerical Score**: 1-5 points based on response quality
3. **Pass Criteria**: Score ≥ 3 considers the response as "passing"
4. **Detailed Feedback**: Textual justification for each evaluation

### Approach Benefits

- **Scalable**: Evaluates multiple models automatically
- **Consistent**: Uniform evaluation criteria
- **Detailed**: Qualitative feedback for each response
- **Cost-effective**: Uses GPT-4o-mini (cheaper than GPT-4)

## 📋 Requirements

- Python 3.13+
- Conda environment manager
- OpenAI API key
- Dependencies listed in `environment.yml`

## 📚 References

- [LlamaIndex Evaluation](https://docs.llamaindex.ai/en/stable/module_guides/evaluating/)
- [CorrectnessEvaluator Documentation](https://docs.llamaindex.ai/en/stable/api_reference/evaluation/correctness/)
- [OpenAI API Documentation](https://platform.openai.com/docs/)