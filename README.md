# Ujjwalit SLM --- A Small Language Model, Trained on Our Own Data

> **Can a company build a useful, company-specific AI assistant without
> relying on expensive LLM APIs?**

Ujjwalit SLM is an experimental project exploring that question. It
takes an open-source Small Language Model (SLM), fine-tunes it on
Ujjwalit Technologies' company-specific data, evaluates its behaviour,
and explores lightweight deployment options.

The goal is to understand how small models can support affordable,
private, and customized enterprise AI applications.

**This is an ongoing experiment---not a claim that the model is
production-ready.** The first fine-tuning run produced mixed evaluation
results, which are documented below.

------------------------------------------------------------------------

## Table of contents

-   [Project overview](#project-overview)
-   [Objectives](#objectives)
-   [Model and approach](#model-and-approach)
-   [Evaluation results](#evaluation-results)
-   [What the results tell us](#what-the-results-tell-us)
-   [Key learnings](#key-learnings)
-   [Project structure](#project-structure)
-   [Getting started](#getting-started)
-   [Fine-tuning configuration](#fine-tuning-configuration)
-   [Failure analysis](#failure-analysis)
-   [Next steps](#next-steps)
-   [Potential enterprise use cases](#potential-enterprise-use-cases)
-   [Contributing](#contributing)
-   [Connect](#connect)
-   [Acknowledgements](#acknowledgements)
-   [License](#license)

------------------------------------------------------------------------

## Project overview

The project explores an end-to-end workflow for adapting a compact
language model to an organization's domain:

1.  Select an open-source instruction-tuned SLM.
2.  Prepare and clean company-specific question-and-answer data.
3.  Fine-tune the model using parameter-efficient fine-tuning (LoRA).
4.  Compare the base and fine-tuned models.
5.  Inspect incorrect and incomplete answers.
6.  Explore local and API-based ways to serve the model.

The initial experiment uses **Qwen2.5-1.5B-Instruct** and a small
Ujjwalit-specific dataset. Training was performed in Google Colab using
a T4 GPU environment.

### Project goals

-   Explore whether a small model can learn an organization's
    terminology and response patterns.
-   Reduce dependence on paid, hosted LLM APIs for suitable workloads.
-   Understand the trade-offs between model size, answer quality,
    latency, privacy, and cost.
-   Build a repeatable pipeline for fine-tuning and evaluating
    domain-specific models.

------------------------------------------------------------------------

## Objectives

The central research question is:

> **How can we make small language models more useful, reliable, and
> context-aware while keeping training and inference costs low?**

A successful enterprise assistant must do more than produce fluent text.
It should answer questions accurately, acknowledge missing information,
follow the organization's context, and be evaluated against realistic
tasks.

------------------------------------------------------------------------

## Model and approach

  -----------------------------------------------------------------------
  Component                           Current experiment
  ----------------------------------- -----------------------------------
  Base model                          Qwen2.5-1.5B-Instruct

  Model size                          Approximately 1.54B parameters

  Fine-tuning                         Supervised fine-tuning with LoRA /
                                      QLoRA

  Quantization                        4-bit loading for memory-efficient
                                      fine-tuning

  Dataset                             Company-specific Q&A, cleaned and
                                      chat-formatted

  Dataset size                        18 examples in the initial
                                      experiment

  Evaluation                          Perplexity, keyword hit rate, and
                                      manual failure analysis

  Training platform                   Google Colab T4 GPU environment

  Serving options being explored      Gradio, FastAPI, and Ollama
  -----------------------------------------------------------------------

### Why a small language model?

A compact model can be easier to run on limited hardware and may be
suitable for narrow, well-defined tasks. However, a smaller model does
not automatically provide accurate answers. Dataset quality, task
design, retrieval, evaluation, and deployment choices all matter.

------------------------------------------------------------------------

## Evaluation results

The first experiment produced mixed results.

  Metric               Base model   Fine-tuned model Observation
  ------------------ ------------ ------------------ -----------------------------------
  Perplexity                28.11              11.66 Improved by approximately 58%
  Keyword hit rate          40.0%              20.0% Decreased by 20 percentage points

### What the results tell us

**Perplexity improved:** The fine-tuned model assigns higher likelihood
to the evaluation text under this test setup. This suggests that the
model adapted to patterns in the fine-tuning data.

**Keyword hit rate decreased:** The model matched fewer expected
keywords after fine-tuning. This may indicate weaker factual response
coverage, changes in answer wording, overfitting, or limitations in the
evaluation method. Manual inspection is needed to identify the cause.

> **Important:** Lower perplexity does not necessarily mean more
> accurate answers. Perplexity and keyword hit rate measure different
> aspects of model behaviour, and neither alone is a complete measure of
> answer quality.

These numbers are from an initial experiment and should not be treated
as a production benchmark.

------------------------------------------------------------------------

## Key learnings

1.  **Fine-tuning is not the same as adding a knowledge base.** SFT can
    teach response formats, terminology, and patterns, but a small
    dataset is not a reliable way to store all company facts.
2.  **Evaluation design matters.** Exact keyword matching can mark a
    correct answer as incorrect when it uses a synonym or different
    phrasing.
3.  **Perplexity is not factual accuracy.** A model can achieve lower
    perplexity and still give incomplete or incorrect answers.
4.  **Data quality is critical.** Clean, representative, well-written
    examples are more useful than noisy examples.
5.  **Small models have trade-offs.** They can reduce resource
    requirements, but complex reasoning and broad knowledge may remain
    limited.
6.  **Retrieval may be a better fit for changing facts.** RAG can
    retrieve relevant company documents at answer time instead of
    relying on fine-tuning to memorize them.

------------------------------------------------------------------------


### How fine-tuning works

Fine-tuning starts with a pre-trained model that already understands general language. We then train it on curated examples from a specific domain so it can better follow the target task, terminology, and response format.

```mermaid
flowchart TD
    A["Pre-trained SLM<br/>General language ability"] --> B["Company-specific examples<br/>Question / answer pairs"]
    B --> C["Data preparation<br/>Clean • validate • format"]
    C --> D["Supervised fine-tuning<br/>LoRA / QLoRA"]
    D --> E["Fine-tuned adapter"]
    E --> F["Base model + adapter"]
    F --> G["Company-focused assistant"]
    G --> H["Evaluation<br/>Quality • factuality • robustness"]
    H --> I{"Good enough?"}
    I -- "No" --> B
    I -- "Yes" --> J["Serve locally or through an API"]
```

### LoRA: what changes during fine-tuning?

Updating every parameter in a large model can be expensive. **LoRA (Low-Rank Adaptation)** keeps the pre-trained weights frozen and learns a small set of additional low-rank matrices inside selected layers.

Conceptually, a layer's weight update is represented as:

\[
W' = W + \Delta W,\qquad \Delta W = BA
\]

Here, `W` is the frozen pre-trained weight matrix, while `A` and `B` are the smaller trainable matrices. The rank `r` controls the size of the adaptation.

```mermaid
flowchart TD
    X["Input hidden states"] --> BASE["Frozen pre-trained weights W"]
    X --> LORA["Trainable LoRA path"]
    LORA --> A["Low-rank matrix A"]
    A --> B["Low-rank matrix B"]
    BASE --> SUM["Combine base output + LoRA update"]
    B --> SUM
    SUM --> Y["Adapted layer output"]
    style BASE fill:#dbeafe,stroke:#2563eb,color:#111827
    style LORA fill:#ffedd5,stroke:#ea580c,color:#111827
```

**In this project:** LoRA targets `q_proj`, `k_proj`, `v_proj`, and `o_proj` in the attention layers. The base model weights remain frozen while the adapter learns from the Ujjwalit Q&A examples.

QLoRA adds another memory-saving step: it loads the frozen base model in low-bit precision (here, 4-bit) while training the LoRA adapter. Quantization reduces memory use; it does not by itself guarantee better answer quality.

### Fine-tuning versus RAG

Fine-tuning and Retrieval-Augmented Generation solve related but different problems. Fine-tuning adapts model behaviour; RAG retrieves relevant information at answer time.

```mermaid
flowchart LR
    Q["User question"] --> RET["Retrieve relevant company documents"]
    RET --> CTX["Question + retrieved context"]
    CTX --> SLM["Fine-tuned SLM"]
    SLM --> ANS["Grounded answer"]
    DOCS["Approved company documents"] --> IDX["Chunk + embed + index"]
    IDX --> RET
    ADAPT["LoRA adapter"] --> SLM
```

A practical enterprise design can combine both: use fine-tuning for response style and task behaviour, and RAG for company facts that may change or need source grounding.

---


## Skills and concepts demonstrated

This project brings together practical skills across the small-language-model lifecycle:

| Area | Skills and concepts |
|---|---|
| Python and ML tooling | Python, PyTorch, Hugging Face Transformers |
| Dataset engineering | Data cleaning, Q&A curation, chat templates, tokenization |
| Model adaptation | Supervised fine-tuning (SFT), LoRA, QLoRA, PEFT |
| Efficient training | 4-bit quantization, gradient accumulation, GPU memory management |
| Evaluation | Perplexity, keyword hit rate, validation, manual error analysis |
| Retrieval concepts | RAG fundamentals, embeddings, document retrieval (planned integration) |
| Model serving | Gradio, FastAPI, Ollama, local inference |
| Engineering practice | Experiment tracking, reproducibility, debugging, documentation |
| Enterprise AI considerations | Privacy, cost-performance trade-offs, factuality, access control, monitoring |

The table describes skills used or explored in this project. Items marked as planned elsewhere in this README should not be interpreted as completed implementation.

---

## Getting started

### Option 1: Google Colab

The notebooks are designed for a Colab workflow. GPU availability
depends on the current Colab environment and account limits; a T4 GPU is
not guaranteed.

1.  Open the fine-tuning notebook: `notebooks/03_finetuning.ipynb`.
2.  In Colab, select **Runtime → Change runtime type → T4 GPU**, if
    available.
3.  Add your Hugging Face token to Colab Secrets as `HF_TOKEN` if the
    model or required resources need authentication.
4.  Review the dataset path and configuration.
5.  Run the notebook cells and inspect the training and evaluation
    outputs.

### Option 2: Run locally with Ollama

If you have a compatible GGUF model, you can create an Ollama model from
a `Modelfile`.

``` bash
# Install Ollama from https://ollama.com

# Create the model from a Modelfile
ollama create ujjwalit-slm -f Modelfile

# Run the model
ollama run ujjwalit-slm
```

You must first export or convert the fine-tuned model into a compatible
GGUF format and ensure the `Modelfile` points to the correct file.

### Option 3: Serve through FastAPI

If the API application and dependencies are present in the repository,
start the server with:

``` bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Example request:

``` bash
curl -X POST "http://localhost:8000/chat" \
  -H "Content-Type: application/json" \
  -d '{"message": "Ujjwalit Technologies ka mission kya hai?"}'
```

The example assumes that the application exposes a `POST /chat`
endpoint. Adjust the command to match the actual implementation.

------------------------------------------------------------------------

## Fine-tuning configuration

The initial LoRA configuration:

``` python
from peft import LoraConfig

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    task_type="CAUSAL_LM",
)
```

Initial training settings:

  Parameter                       Value
  ----------------------------- -------
  Epochs                              3
  Per-device batch size               2
  Gradient accumulation steps         4
  Learning rate                    2e-4
  Maximum sequence length           512

These are experiment settings, not universally optimal values. They
should be tuned using a held-out validation set and monitored for
overfitting.

------------------------------------------------------------------------

## Failure analysis

  -----------------------------------------------------------------------
  Potential issue         What to inspect         Possible response
  ----------------------- ----------------------- -----------------------
  Missing information     Model says it does not  Improve coverage or
                          know or omits key facts retrieve the relevant
                                                  source with RAG

  Overfitting             Training performance    Reduce epochs, tune
                          improves while          learning rate, and
                          validation or answer    improve data diversity
                          quality degrades        

  Strict evaluation       Correct answers use     Add synonyms and use
                          different words from    semantic evaluation
                          the expected keywords   alongside exact
                                                  matching

  Factual errors          Model gives a confident Add retrieval,
                          but unsupported answer  source-grounded answer
                                                  generation, and
                                                  abstention behaviour

  Poor response format    Model ignores the       Improve chat templates
                          expected structure or   and include
                          instructions            representative
                                                  instruction examples
  -----------------------------------------------------------------------

------------------------------------------------------------------------

## Potential enterprise use cases

The longer-term goal is to explore affordable, customized AI assistants
for organizations.

A company-specific assistant could potentially:

-   Answer questions about internal policies, processes, and
    documentation.
-   Help employees find information across approved company documents.
-   Support internal knowledge search and onboarding.
-   Run on controlled infrastructure where data governance is important.
-   Reduce API usage for suitable, well-defined workloads.

A practical architecture may combine a small language model with **RAG,
access controls, document permissions, evaluation, and monitoring**.
Fine-tuning can help with behaviour and task format, while retrieval
supplies up-to-date company knowledge.

The actual cost advantage depends on hardware, traffic, maintenance,
model quality, and the cost of operating the system. Local deployment
also requires appropriate security and access controls.

------------------------------------------------------------------------


> **Diagram note:** The diagrams above use Mermaid syntax. GitHub renders Mermaid diagrams in Markdown files.

## Contributing

Suggestions, technical feedback, and contributions are welcome.

1.  Fork the repository.

2.  Create a feature branch:

    ``` bash
    git checkout -b feature/improvement
    ```

3.  Commit your changes:

    ``` bash
    git commit -m "Add improvement"
    ```

4.  Push the branch:

    ``` bash
    git push origin feature/improvement
    ```

5.  Open a Pull Request.

Please do not include confidential company information, private
datasets, or credentials in contributions.

------------------------------------------------------------------------

## Connect

-   **GitHub:** [Ujjwalpaliwal](https://github.com/Ujjwalpaliwal)
-   **LinkedIn:** [Ujjwal
    Paliwal](https://linkedin.com/in/ujjwalpaliwal)
-   **Website:** [Ujjwalit Technologies](https://www.ujjwalit.co.in/)

------------------------------------------------------------------------

## Acknowledgements

-   [Qwen Team](https://huggingface.co/Qwen) for the base model.
-   [Hugging Face](https://huggingface.co/) for Transformers, PEFT, and
    the model ecosystem.
-   [Google Colab](https://colab.research.google.com/) for the
    notebook-based GPU environment.
-   [Ujjwalit Technologies](https://www.ujjwalit.co.in/) for the project
    context and company-specific data.

------------------------------------------------------------------------

## License

This project is intended to use the MIT License. See the
[`LICENSE`](LICENSE) file for the full terms. Add the license file to
the repository before describing the project as MIT-licensed.

------------------------------------------------------------------------

::: {align="center"}
**Building Technology. Empowering People. Creating Impact.**

⭐ If you find this experiment useful, consider starring the repository.
:::
