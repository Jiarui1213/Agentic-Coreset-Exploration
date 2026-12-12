<div align="center">
<h1>Agentic Coreset Exploration (ACE)</h1>
<h3><em>Coreset-Guided Exploration for Efficient AutoResearch in Medical Imaging</em></h3>
<p>
    <a href="#-about"><b>💡 About</b></a> •
    <a href="#-clone-and-use-ace"><b>🚀 Clone and Use ACE</b></a> •
    <a href="#-results"><b>🎯 Results</b></a> •
    <a href="#-experiments"><b>🧪 Experiments</b></a> •
    <a href="#-how-ace-works"><b>🔍 How ACE Works</b></a>
</p>
<img src="./assets/framework.png" alt="Overview of the ACE framework" width="85%">
</div>

## 💡 About

**Agentic Coreset Exploration (ACE)** is a two-step automated agentic research framework that combines coreset-guided exploration with full-data refinement. At the coreset step, ACE uses medical knowledge to guide pipeline design and explores candidates using representative and diverse coreset banks, reducing exploration cost. At the full-data step, ACE evaluates and refines promising pipelines using the full training set, while prioritizing distinct candidates to broaden search coverage. ACE delivers:

- **Significant Performance Gains:** Across five medical imaging tasks and two LLM backbones, ACE improves the average performance by **11.5 points** over the strongest baselines.
- **Improved Search Efficiency:** ACE reaches baseline methods' performance with **less than half** of the computational budget.
- **Better Search Reliability:** Under a 3-hour budget, ACE produces a usable pipeline in **24 of 25** runs (failure rate **4%**), while the failure rates of AIDE, ML-Master and R&D-Agent are all at least 20%.
- **Backbone and Task Generality:** ACE delivers consistent gains with DeepSeek-V4.1-Flash and GPT-5 without backbone-specific modifications, across segmentation, detection, classification, and image quality and enhancement.

<div align="center">
  <img src="./assets/main_results.png" alt="Main results of ACE and baseline methods across five medical imaging tasks" width="90%">
  <br><em>Main results across five medical imaging tasks with GPT-5.</em>
</div>

## 🚀 Clone and Use ACE

You need Linux x86_64, one NVIDIA GPU per run (compute capability 7.0 or newer), and an API key for an LLM of your choice.

#### 1\. Environment Setup

```bash
git clone https://github.com/Jiarui1213/Agentic-Coreset-Exploration.git
cd Agentic-Coreset-Exploration
conda env create -f environment.yml   # Python 3.11 and pinned dependencies
conda activate ace
```

Without conda, use any Python 3.11 environment and run `bash install.sh`.

#### 2\. API Key and Model

Fill in the three values in `.env`. For example, for [OpenRouter](https://openrouter.ai) with the model used in our experiments:

```bash
ACE_API_KEY=<your key>
ACE_API_BASE_URL=https://openrouter.ai/api/v1
ACE_MODEL=deepseek/deepseek-v4.1-flash
```

#### 3\. Task Data

ACE runs five tasks from [ReX-MLE](https://github.com/rajpurkarlab/ReX-MLE) (commit `b3d8f7c3ff1df5af46d8f3e5312760af3ad18a53`). The data is not included here. Obtain and prepare it with ReX-MLE's tools, under each dataset's own terms.

| ACE task | ReX-MLE challenge |
| :--- | :--- |
| `usenhance` | `usenhance` |
| `isles22` | `isles22` |
| `neurips-cellseg` | `neurips-cellseg` |
| `topcow-mra-cls` | `topcow-track2-task3` |
| `dentex` | `dentex` |

Arrange the files as follows. The default location is `../task` next to this repository; pass `--task-root` to use another one.

```text
<task-root>/
├── benchmark/   # the contents of the rex-mle/ folder in the ReX-MLE repository
└── data/        # ReX-MLE data: <challenge>/prepared/{public,private}/
```

#### 4\. Run Example

```bash
python run.py usenhance --hours 3 --lf 0.5 --coreset 0.2 --gpu 0
```

This runs ACE on `usenhance` with a 3-hour budget, half of it on coresets of 20% of the training cases, on GPU 0.

## 🎯 Results

#### Performance on Medical Imaging Tasks

ACE consistently outperforms all baseline methods across different tasks. Across the five tasks and both backbones, ACE improves the average performance by 11.5 points over the strongest baselines.

Score and improvement over AIDE (Imp.):

| Backbone | Method | NeurIPS-CellSeg<br>F1 (Imp.) | ISLES'22<br>Dice (Imp.) | DENTEX<br>AP (Imp.) | TopCoW-MRA-Cls<br>ACC (Imp.) | USenhance<br>LNCC (Imp.) | Average<br>(Imp.) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **DeepSeek-V4.1-Flash** | AIDE | 0.35 (0.00) | 0.47 (0.00) | 0.01 (0.00) | 0.24 (0.00) | 0.06 (0.00) | 0.23 (0.00) |
| | ML-Master | 0.35 (0.00) | 0.44 (-0.03) | 0.06 (+0.05) | 0.17 (-0.07) | 0.10 (+0.04) | 0.22 (-0.01) |
| | R&D-Agent | 0.20 (-0.15) | 0.64 (+0.17) | 0.02 (+0.01) | 0.16 (-0.08) | 0.09 (+0.03) | 0.22 (-0.01) |
| | **ACE** | **0.53 (+0.18)** | **0.67 (+0.20)** | **0.13 (+0.12)** | **0.28 (+0.04)** | **0.17 (+0.11)** | **0.36 (+0.13)** |
| **GPT-5** | AIDE | 0.04 (0.00) | 0.04 (0.00) | 0.09 (0.00) | 0.33 (0.00) | 0.11 (0.00) | 0.12 (0.00) |
| | ML-Master | 0.04 (0.00) | Fail (-0.04) | 0.08 (-0.01) | 0.33 (0.00) | 0.13 (+0.02) | 0.12 (0.00) |
| | R&D-Agent | 0.36 (+0.32) | 0.02 (-0.02) | 0.09 (0.00) | 0.09 (-0.24) | Fail (-0.11) | 0.11 (-0.01) |
| | **ACE** | **0.50 (+0.46)** | **0.52 (+0.48)** | **0.15 (+0.06)** | **0.37 (+0.04)** | **0.15 (+0.04)** | **0.34 (+0.22)** |

> **Note:** Average performance over five independent runs on the test split, with a computational budget of 3 hours on DeepSeek-V4.1-Flash and 24 hours on GPT-5. **Bold** indicates the best performance.

#### Performance Scaling and Compute Efficiency

ACE consistently achieves higher scores under matched budgets. Its results under 6- and 12-hour budgets are comparable to those of the baselines under 12- and 24-hour budgets, and it surpasses the best baseline's 24 h performance within 6 h (DeepSeek-V4.1-Flash; see below).

<div align="center">
  <img src="./assets/budget.png" alt="Performance vs. computational budget of ACE and baseline methods" width="90%">
  <br><em>Performance vs. computational budget of ACE and baseline methods.</em>
</div>

#### Search Reliability

A search run is considered a failure if no candidate pipeline completes evaluation with a nonzero task score within the computational budget. Failure rates over five runs per task under a 3-hour budget:

| Task | AIDE | ML-Master | R&D-Agent | ACE |
| :--- | :---: | :---: | :---: | :---: |
| NeurIPS-CellSeg | 20% | 20% | 40% | 0% |
| ISLES'22 | 20% | 0% | 0% | 0% |
| DENTEX | 60% | 40% | 40% | 0% |
| TopCoW-MRA-Cls | 20% | 40% | 20% | 20% |
| USenhance | 40% | 20% | 0% | 0% |
| **Overall** | 32% | 24% | 20% | **4%** |

## 🧪 Experiments

#### 1\. Run All Tasks

Run all five tasks with the default settings:

```bash
python run.py all --gpu 0               # 3-hour budget per task
python run.py all --hours 24 --gpu 0    # 24-hour budget per task
```

The tasks run one after another on one GPU. To run them in parallel, start one command per task, each with a different `--gpu`.

> **Note:** Our experiments used NVIDIA H100 GPUs. Set `ACE_MODEL` to `deepseek/deepseek-v4.1-flash` or `openai/gpt-5` to choose the backbone.

#### 2\. Options

| Option | Default | Meaning |
| :--- | :--- | :--- |
| `TASK ...` | (required) | `all`, or one or more of `usenhance isles22 neurips-cellseg topcow-mra-cls dentex` |
| `--hours` | `3` | Search budget per task; final grading may take longer |
| `--lf` | `0.5` | Share of the budget for low fidelity (coreset training); full fidelity gets the rest |
| `--coreset` | `0.2` | Fraction of the training cases used per low-fidelity epoch |
| `--model` | `$ACE_MODEL` | Model name as the API spells it |
| `--task-root` | `../task` | Prepared task data |
| `--output-root` | `./runs` | Where run directories go |
| `--gpu` | `$CUDA_VISIBLE_DEVICES` | One GPU index or UUID |

Preparation (task setup, validation split, coreset selection) counts toward the budget.

## 🔍 How ACE Works

ACE is a two-step automated agentic research framework that efficiently identifies high performing medical imaging pipelines within a fixed computational budget. It consists of three modules, shown in the figure at the top: medical knowledge integration, coreset-guided exploration, and full-data refinement.

**1. Medical Knowledge Integration.** Before the search process, ACE establishes a fixed split of the data into disjoint training and validation sets. The agent profiles the training set to identify characteristics relevant to the task requirements. Together with the available computational resources, this profile guides the retrieval and assessment of relevant existing works and reference implementations. The resulting training-data observations and source excerpts form a task-specific knowledge context, which informs candidate generation.

**2. Coreset-Guided Exploration.** ACE conducts the coreset step on coresets drawn from the training set for the first half of the budget.
- **Coreset Selection.** The agent writes and executes its own selection script to build two banks of coresets. Representative coresets emphasize coverage of the main training distribution with limited redundancy, whereas diverse coresets prioritize distinct, less-covered patterns.
- **Candidate Evaluation.** ACE allocates an initial portion of each candidate's epoch budget to the representative bank and the remaining epochs to the diverse bank, using one coreset per round. Each candidate is evaluated on the shared validation set. To encourage broader exploration, ACE discounts revisions that leave the executable pipeline unchanged.
- **Budget-Aware Tree Search.** ACE selects which candidate to draft, revise or repair next with a budget-aware Upper Confidence Bounds (UCB) priority. Its exploration coefficient decreases slowly at first and more rapidly as the budget is consumed.

**3. Full-Data Refinement.** ACE spends the remaining budget on the full-data step. It begins by training the candidate with the highest coreset score from scratch on the full training set, then continues expanding the existing tree, evaluating additional candidates on full data and extending branches with new revisions. To encourage exploration of distinct pipelines, ACE weights the full-data reward by a diversity weight based on tree distance, favoring candidates that differ from those already evaluated on full data. When the budget is exhausted, ACE returns the candidate with the highest full-data validation score.

The paper describes the method in full.

## 🫡 Acknowledgement

We thank the authors of [AIDE](https://github.com/WecoAI/aideml), [ML-Master](https://github.com/sjtu-sai-agents/ML-Master), [MLEvolve](https://github.com/InternScience/MLEvolve) and [ReX-MLE](https://github.com/rajpurkarlab/ReX-MLE) for their work.

ACE is released under the [MIT License](LICENSE). The adapted AIDE interpreter retains its [original MIT notice](ace/LICENSE).
