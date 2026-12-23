
import logging
import json
import re

from config import EVALUATION_ENABLED


logger = logging.getLogger(__name__)


# --------------------------------------------------
# Common evaluation helper
# --------------------------------------------------

def _evaluate_score(prompt, llm, evaluation_name):
    """Run an LLM evaluation and return its score and details."""

    try:
        response = llm.invoke(prompt)

        content = (
            response.content
            if hasattr(response, "content")
            else str(response)
        )

        match = re.search(r"\{.*\}", content, re.DOTALL)

        if not match:
            raise ValueError("Invalid evaluation response")

        result = json.loads(match.group())

        if not isinstance(result, dict):
            raise ValueError("Evaluation response must be a JSON object")

        score = result.get("score")
        reason = result.get("reason")

        if (
            not isinstance(score, (int, float))
            or isinstance(score, bool)
            or not 0 <= score <= 100
            or not isinstance(reason, str)
        ):
            raise ValueError("Invalid evaluation score")

        logger.info(
            "%s completed | Score: %.2f",
            evaluation_name,
            score,
        )

        return result

    except Exception:
        logger.exception("%s failed", evaluation_name)

        return {
            "score": None,
            "reason": f"{evaluation_name} could not be completed.",
            "error": "Evaluation failed.",
        }


# --------------------------------------------------
# Retrieval relevance
# --------------------------------------------------

def evaluate_retrieval(question, documents, llm):
    """Evaluate the relevance of retrieved document chunks."""

    if not EVALUATION_ENABLED:
        return None

    if not documents:
        return {
            "total_chunks": 0,
            "relevant_chunks": 0,
            "relevance_score": 0,
            "evaluations": [],
        }

    context = "\n\n".join(
        f"Chunk {i + 1}:\n{doc.page_content}"
        for i, doc in enumerate(documents)
    )

    prompt = f"""
Evaluate whether each retrieved chunk is relevant
to answering the user's question.

Question:
{question}

Retrieved chunks:
{context}

A chunk is relevant if it provides useful information
for answering the question, even if it does not contain
the complete answer.

Evaluate every chunk independently.

Return ONLY a JSON array:

[
    {{
        "chunk": 1,
        "relevant": 1,
        "reason": "Brief explanation."
    }},
    {{
        "chunk": 2,
        "relevant": 0,
        "reason": "Brief explanation."
    }}
]

Rules:
- Use 1 for relevant and 0 for irrelevant.
- Provide a short reason for each classification.
- Do not invent information.
- Include exactly one evaluation for every chunk.
"""

    try:
        response = llm.invoke(prompt)

        content = (
            response.content
            if hasattr(response, "content")
            else str(response)
        )

        match = re.search(r"\[.*\]", content, re.DOTALL)

        if not match:
            raise ValueError("Invalid evaluation response")

        evaluations = json.loads(match.group())

        if (
            not isinstance(evaluations, list)
            or len(evaluations) != len(documents)
        ):
            raise ValueError("Invalid number of evaluations")

        for i, result in enumerate(evaluations, start=1):
            if (
                not isinstance(result, dict)
                or type(result.get("chunk")) is not int
                or result["chunk"] != i
                or type(result.get("relevant")) is not int
                or result["relevant"] not in (0, 1)
                or not isinstance(result.get("reason"), str)
            ):
                raise ValueError("Invalid chunk evaluation")

        relevant_chunks = sum(
            result["relevant"] for result in evaluations
        )

        total_chunks = len(documents)

        return {
            "total_chunks": total_chunks,
            "relevant_chunks": relevant_chunks,
            "relevance_score": round(
                relevant_chunks / total_chunks * 100, 2
            ),
            "evaluations": evaluations,
        }

    except Exception:
        logger.exception("Retrieval evaluation failed")

        return {
            "total_chunks": len(documents),
            "relevant_chunks": None,
            "relevance_score": None,
            "evaluations": [],
            "error": "Retrieval evaluation could not be completed.",
        }


# --------------------------------------------------
# Answer relevance
# --------------------------------------------------

def evaluate_answer_relevance(question, answer, llm):
    """Evaluate whether the answer addresses the question."""

    if not EVALUATION_ENABLED:
        return None

    if not answer:
        return {
            "score": 0,
            "reason": "Answer is empty.",
            "missing_aspects": [],
        }

    prompt = f"""
Evaluate how well the answer addresses the question.

Question:
{question}

Answer:
{answer}

Consider whether the answer directly addresses all
important parts of the question.

Identify any important aspects of the question
that the answer has not addressed.

Do not evaluate factual correctness or faithfulness.

Return ONLY a JSON object:

{{
    "score": 90,
    "reason": "Brief explanation.",
    "missing_aspects": [
        "An important part of the question that was not addressed."
    ]
}}

Rules:
- Score from 0 to 100.
- Use an empty list if no important aspects are missing.
- Do not list minor details as missing aspects.
"""

    result = _evaluate_score(
        prompt, llm, "Answer relevance evaluation"
    )

    if result.get("score") is not None:

        missing_aspects = result.get("missing_aspects")

        if (
            not isinstance(missing_aspects, list)
            or not all(
                isinstance(item, str)
                for item in missing_aspects
            )
        ):
            logger.warning("Invalid missing_aspects format")

            return {
                "score": None,
                "reason": "Invalid answer relevance response.",
                "error": "Evaluation failed.",
            }

    return result


# --------------------------------------------------
# Faithfulness
# --------------------------------------------------

def evaluate_faithfulness(answer, context, llm):
    """Evaluate whether the answer is supported by context."""

    if not EVALUATION_ENABLED:
        return None

    if not answer or not context:
        return {
            "score": 0,
            "reason": "Answer or context is empty.",
            "unsupported_claims": [],
        }

    prompt = f"""
Evaluate whether the answer is supported by the retrieved context.

Retrieved context:
{context}

Answer:
{answer}

Rules:
- Check the factual claims made in the answer.
- Identify invented, unsupported or contradictory claims.
- Do not use outside knowledge.
- Do not penalize the answer for omitting information.
- A technically correct claim is still unsupported if
  the retrieved context does not establish it.
- For every unsupported claim, identify the claim,
  the chunk numbers that provide evidence, if any,
  and briefly explain why it is unsupported.
- Use the chunk numbers exactly as labelled in the context.
- If no chunk supports a claim, use an empty list.
- Do not mark a claim unsupported merely because it
  is expressed using different wording from the context.

Return ONLY a JSON object:

{{
    "score": 90,
    "reason": "Brief explanation.",
    "unsupported_claims": [
        {{
            "claim": "The unsupported factual claim.",
            "supporting_chunks": [],
            "explanation": "Why the retrieved context does not support it."
        }}
    ]
}}

Rules:
- Score from 0 to 100.
- Use an empty list if all factual claims are supported.
- Include only genuinely unsupported or contradictory claims.
"""

    result = _evaluate_score(
        prompt, llm, "Faithfulness evaluation"
    )

    if result.get("score") is not None:

        claims = result.get("unsupported_claims")

        if not isinstance(claims, list):
            logger.warning("Invalid unsupported_claims format")

            return {
                "score": None,
                "reason": "Invalid faithfulness response.",
                "error": "Evaluation failed.",
            }

        for claim in claims:
            if (
                not isinstance(claim, dict)
                or not isinstance(claim.get("claim"), str)
                or not isinstance(claim.get("supporting_chunks"), list)
                or not isinstance(claim.get("explanation"), str)
                or not all(
                    type(chunk) is int
                    for chunk in claim["supporting_chunks"]
                )
            ):
                logger.warning("Invalid unsupported claim format")

                return {
                    "score": None,
                    "reason": "Invalid faithfulness response.",
                    "error": "Evaluation failed.",
                }

    return result
