import json
import os
import sys
from google import genai
from pydantic import BaseModel, Field


class ConflictAnalysis(BaseModel):
    conflicting_claim: str = Field(
        description="The main claim on which Paper A and Paper B disagree."
    )
    conflict_type: str = Field(
        description=(
            "One of: contradictory_results, methodological_disagreement, "
            "replication_failure, definition_scope_mismatch, "
            "effect_size_disagreement, outdated_information"
        )
    )
    explanation: str = Field(
        description="Two to four sentences explaining the disagreement."
    )


def get_client():
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        print("ERROR: GEMINI_API_KEY environment variable is not set.")
        print('Run this in PowerShell first: $env:GEMINI_API_KEY="ApiKey"')
        sys.exit(1)
    return genai.Client(api_key=api_key)


PAIRS = [
    {
        "pair_id": "pair1",
        "abstract_a": (
            "In recent years, deep neural networks have yielded immense success on speech recognition, "
            "computer vision and natural language processing. However, the exploration of deep neural networks "
            "on recommender systems has received relatively less scrutiny. In this work, we strive to develop "
            "techniques based on neural networks to tackle the key problem in recommendation -- collaborative "
            "filtering -- on the basis of implicit feedback. To tackle the limitation of inner product, we propose "
            "a general framework named NCF, short for Neural network-based Collaborative Filtering. Extensive "
            "experiments on two real-world datasets show significant improvements of our proposed NCF framework "
            "over the state-of-the-art methods. Empirical evidence shows that using deeper layers of neural "
            "networks offers better recommendation performance."
        ),
        "abstract_b": (
            "Embedding based models have been the state of the art in collaborative filtering for over a decade. "
            "Recently, neural variants that replace the dot product with a learned similarity (such as a multi-layer "
            "perceptron, MLP) have been proposed. We revisit the experiments from the neural collaborative filtering "
            "(NCF) paper and show that with a proper hyperparameter selection, a simple dot product substantially "
            "outperforms the proposed learned similarities. Moreover, we show that MLPs are nontrivial to train to "
            "approximate a dot product, and we provide theoretical reasons for why dot products are a better default."
        ),
    },
    {
        "pair_id": "pair2",
        "abstract_a": (
            "Large language models (LLMs) have been increasingly used to interact with external environments as "
            "goal-driven agents. However, it remains challenging for these language agents to quickly and efficiently "
            "learn from trial-and-error. We propose Reflexion, a novel framework to reinforce language agents not by "
            "updating weights, but instead through linguistic feedback. Concretely, Reflexion agents verbally reflect "
            "on task feedback signals, then maintain their own reflective text in an episodic memory buffer to induce "
            "better decision-making in subsequent trials. Reflexion obtains significant improvements over a baseline "
            "agent across diverse tasks (sequential decision-making, coding, language reasoning)."
        ),
        "abstract_b": (
            "Large Language Models (LLMs) have emerged as a groundbreaking technology for their proficiency in language "
            "understanding and generation. Recently, a branch of research has explored the potential of LLMs to self-correct "
            "their own responses. In this paper, we critically examine the role of self-correction in LLMs, focusing on "
            "reasoning tasks. Our investigation reveals that LLMs struggle to self-correct their reasoning without external "
            "feedback, and at times, their performance even degrades after self-correction."
        ),
    },
    {
        "pair_id": "pair3",
        "abstract_a": (
            "We explore how generating a chain of thought -- a series of intermediate reasoning steps -- significantly "
            "improves the ability of large language models to perform complex reasoning. In particular, we show how such "
            "reasoning abilities emerge naturally in sufficiently large language models via a simple method called "
            "chain-of-thought prompting. Experiments on three large language models show that chain-of-thought prompting "
            "improves performance on a range of arithmetic, commonsense, and symbolic reasoning tasks, achieving "
            "state-of-the-art accuracy on the GSM8K benchmark of math word problems."
        ),
        "abstract_b": (
            "Recent advancements in Large Language Models (LLMs) have sparked interest in their formal reasoning capabilities, "
            "particularly in mathematics. The GSM8K benchmark is widely used to assess the mathematical reasoning of models "
            "on grade-school-level questions. We introduce GSM-Symbolic, an improved benchmark created from symbolic templates "
            "that allow for the generation of a diverse controllable set of questions. Our findings reveal that LLMs exhibit "
            "noticeable variance when responding to different instantiations of the same question, and their performance "
            "drops significantly (up to 65%) when a single seemingly irrelevant clause is added."
        ),
    },
]

ALLOWED_TYPES = (
    "contradictory_results, methodological_disagreement, replication_failure, "
    "definition_scope_mismatch, effect_size_disagreement, outdated_information"
)


def prompt_strategy_1(abstract_a: str, abstract_b: str) -> str:
    return f"""Compare the two scientific abstracts below and identify their core disagreement.
Return JSON with these exact keys:
- "conflicting_claim": the main claim on which the papers disagree
- "conflict_type": one of [{ALLOWED_TYPES}]
- "explanation": two to four sentences explaining the disagreement

Paper A:
{abstract_a}

Paper B:
{abstract_b}
"""


def prompt_strategy_2(abstract_a: str, abstract_b: str) -> str:
    return f"""You are an expert scientific reviewer analyzing disagreements between research papers.
First, compare Paper A's claim and setup against Paper B's findings. Distinguish carefully between:
- "replication_failure": Paper B explicitly re-runs Paper A's experiments and fails to reproduce the advantage.
- "contradictory_results": Both papers test the same capability and reach opposite conclusions.
- "methodological_disagreement": Differences in evaluation setup, datasets, or metrics lead to different conclusions.

Example:
Paper A: "Method X improves image classification accuracy on CIFAR-10 by 4%."
Paper B: "We re-evaluate Method X on CIFAR-10 with standard data augmentation and find 0% gain over baseline."
Output:
{{"conflicting_claim": "Method X improves classification accuracy on CIFAR-10.", "conflict_type": "replication_failure", "explanation": "Paper A reports a 4% accuracy gain from Method X on CIFAR-10. Paper B repeats the evaluation with proper baseline augmentation and finds no improvement, indicating the initial gain did not replicate."}}

Now analyze the following pair and return JSON with keys "conflicting_claim", "conflict_type", and "explanation" (2-4 sentences):

Paper A:
{abstract_a}

Paper B:
{abstract_b}
"""


def run():
    client = get_client()
    model_name = "gemini-3.5-flash-lite"
    os.makedirs("outputs", exist_ok=True)

    strategies = {
        "strategy1_zeroshot": prompt_strategy_1,
        "strategy2_fewshot_structured": prompt_strategy_2,
    }

    print(f"Running experiments using model: {model_name}")
    for strat_name, prompt_fn in strategies.items():
        for pair in PAIRS:
            prompt = prompt_fn(pair["abstract_a"], pair["abstract_b"])
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=genai.types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=ConflictAnalysis,
                    temperature=0.0,
                ),
            )
            result = json.loads(response.text)
            out_path = f"outputs/{pair['pair_id']}_{strat_name}.json"
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(result, f, indent=2)
            print(f"Saved {out_path} -> {result['conflict_type']}")

    print("Done! All 6 output files saved in outputs/.")


if __name__ == "__main__":
    run()
