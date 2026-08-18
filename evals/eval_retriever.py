import json

from dotenv import load_dotenv

from deepeval import evaluate
from deepeval.test_case import LLMTestCase
from deepeval.metrics import ContextualRecallMetric, ContextualPrecisionMetric
from deepeval.evaluate import AsyncConfig

from src.retriever import build_retriever
from evals.custom_judge import GeminiJudge, GroqJudge
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


load_dotenv()

GOLDEN_PATH = "goldens/retriever_goldens.json"
# JUDGE_MODEL = "gpt-4.1-mini"
JUDGE_MODEL = GroqJudge()
THRESHOLD = 0.7


# 1. LOAD the golden set --- the fixed, human-authored truth
with open(GOLDEN_PATH) as f:
    goldens = json.load(f)


# 2. RUN THE RETRIEVER on each question to fill retrieval_context,
#    then build one test case per golden.
retriever = build_retriever()

test_cases = []

for g in goldens:
    retrieved = retriever.invoke(g["query"])
    retrieval_context = [doc.page_content for doc in retrieved]

    test_cases.append(
        LLMTestCase(
            input=g["query"],
            expected_output=g["ideal_answer"],
            retrieval_context=retrieval_context,
            actual_output="(generator not evaluated in this run)",
        )
    )


# SINGLE TEST CASE ONLY

# input_query = "where can a rag chatbot go wrong?"
# retrieved = retriever.invoke(input_query)
# retrieval_context = [doc.page_content for doc in retrieved]

# test_cases = [
#     LLMTestCase(
#             input=input_query,
#             expected_output="A RAG chatbot has two main failure points, corresponding to its two components: the retriever and the generator. The first failure is when the retriever fetches the wrong documents\u2014if it brings back wrong documents, the generator will produce wrong answers based on that wrong context. The second failure is when the retriever works properly but the generator ignores the retrieved context, hallucinates, and gives a wrong answer anyway. Both components need to work properly for the overall application to work.",
#             retrieval_context=retrieval_context,
#             actual_output="(generator not evaluated in this run)",
#         )
# ]
# 3. THE METRICS --- recall (did we miss?) and precision (ranked well?)
metrics = [
    ContextualRecallMetric(
        threshold=THRESHOLD,
        model=JUDGE_MODEL,
        include_reason=False,
        async_mode=False
        ),
    ContextualPrecisionMetric(
        threshold=THRESHOLD,
        model=JUDGE_MODEL,
        include_reason=False,
        async_mode=False),
]

# test_cases = test_cases[5]
# for i, tc in enumerate(test_cases):
#     print("\n" + "=" * 100)
#     print(f"TEST CASE {i}")
#     print("=" * 100)

#     print("INPUT:")
#     print(tc.input)

#     print("\nEXPECTED:")
#     print(tc.expected_output)

#     print("\nRETRIEVAL CONTEXT:")
#     for j, ctx in enumerate(tc.retrieval_context):
#         print(f"\n--- NODE {j} ---")
#         print(ctx)

# 4. EVALUATE --- every metric on every case, batched + parallel, with a printed report
evaluate(
    test_cases=test_cases,
    metrics=metrics,
    async_config=AsyncConfig(
        run_async=True,
        max_concurrent=1,
        throttle_value=60
    ),
    hyperparameters={
        "retriever": "base_k5",          # vs "reranked" when you swap it in
        "embedding_model": "text-embedding-3-small",
        "chunk_size": 1000,
        "chunk_overlap": 150,
        "top_k": 5,
        "judge_model": JUDGE_MODEL.get_model_name(),
        "golden_set": GOLDEN_PATH,
    },
)