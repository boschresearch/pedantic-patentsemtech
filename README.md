# PEDANTIC: A Dataset for the Automatic Examination of Definiteness in Patent Claims

[![arXiv](https://img.shields.io/badge/arXiv-2505.21342-b31b1b.svg?style=for-the-badge)](https://arxiv.org/abs/2505.21342)



## Abstract

> Patent claims define the scope of protection for an invention. If there are ambiguities in a claim, it is rejected by the patent office. In the US, this is referred to as indefiniteness (35 U.S.C § 112(b)) and is among the most frequent reasons for patent application rejection. The development of automatic methods for patent definiteness examination has the potential to make patent drafting and examination more efficient, but no annotated dataset has been published to date. We introduce PEDANTIC (Patent Definiteness Examination Corpus), a novel dataset of 14k US patent claims from patent applications relating to Natural Language Processing (NLP), annotated with reasons for indefiniteness. We construct PEDANTIC using a fully automatic pipeline that retrieves office action documents from the USPTO and uses Large Language Models (LLMs) to extract the reasons for indefiniteness. A human validation study confirms the pipeline's accuracy in generating high-quality annotations. To gain insight beyond binary classification metrics, we implement an LLM-as-Judge evaluation that compares the free-form reasoning of every model-cited reason with every examiner-cited reason. We show that LLM agents based on Qwen 2.5 32B and 72B struggle to outperform logistic regression baselines on definiteness prediction, even though they often correctly identify the underlying reasons. PEDANTIC provides a valuable resource for patent AI researchers, enabling the development of advanced examination models. We will publicly release the dataset and code.


## Installation

```bash
uv sync
source .venv/bin/activate
```

## How to use

### Load Dataset

```py
import pedantic

dataset = pedantic.PEDANTICDataset()
```

### Run Baseline LLM Agent Prediction

```bash
vllm serve ...  # start llm server (optional if using proprietary model)
python src/pedantic/predict_llm.py \
    --base_url "http://localhost:8000/v1"  # point script to openai compatible API server
```

### Evaluate Run

```bash
args=(
    --run_dirs logs/run/llm  # run dir created by prediction script
    --base_url "http://localhost:8000/v1"  # point script to openai compatible API server for judge
)
python src/pedantic/evaluate.py "${args[@]}"
```

## License

The code is released under the MIT license, see [LICENSE](LICENSE).

The data is released under [CC-BY](https://creativecommons.org/licenses/by/4.0/).
