# Databricks notebook source
# MAGIC %md
# MAGIC # Aligning LLM Judges with Human Feedback
# MAGIC
# MAGIC This notebook walks the full alignment workflow end-to-end:
# MAGIC
# MAGIC 1. **Create an initial judge** with `make_judge()`
# MAGIC 2. **Generate traces** from a real application and run the judge on each
# MAGIC 3. **Collect human feedback** (both programmatically and via the Review App)
# MAGIC 4. **Align the judge** with `SIMBAAlignmentOptimizer`
# MAGIC 5. **Register and validate** the aligned judge against a held-out set
# MAGIC
# MAGIC Use case: a **product description generator** for an e-commerce catalog. The judge rates each description as `excellent`, `good`, `fair`, or `poor`. We'll seed the human feedback with intentional disagreement so the alignment step has something to learn — in a real workshop, the disagreement would come naturally from your SMEs.
# MAGIC
# MAGIC ### Why this matters
# MAGIC
# MAGIC Generic LLM judges encode generic taste. Your domain has specific quality criteria — what "excellent" means for a luxury watch description is different from what it means for a SaaS feature description. **Alignment teaches the judge what your SMEs actually value**, and per the Databricks docs typically lifts judge–human agreement by 30–50% versus the baseline.
# MAGIC
# MAGIC One important framing: human feedback used for alignment is **SME ground-truth labels against a rubric**, not preference votes from end users. The first is the right input for alignment; the second is preference data that needs to be vetted into a rubric first.

# COMMAND ----------

# MAGIC %pip install --upgrade "mlflow[databricks]>=3.4.0" dspy
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Setup

# COMMAND ----------

import mlflow
from databricks.sdk import WorkspaceClient

# Create a dedicated experiment for the alignment run
EXPERIMENT_NAME = "/Users/wenwen.xie@databricks.com/new"
try:
    experiment_id = mlflow.create_experiment(EXPERIMENT_NAME)
except Exception:
    experiment_id = mlflow.get_experiment_by_name(EXPERIMENT_NAME).experiment_id
mlflow.set_experiment(experiment_id=experiment_id)

print(f"Using experiment: {EXPERIMENT_NAME}  (id={experiment_id})")

# Databricks-hosted Claude for the application + judges
w = WorkspaceClient()
client = w.serving_endpoints.get_open_ai_client()
APP_MODEL = "databricks-claude-sonnet-4-5"
JUDGE_MODEL = "databricks:/databricks-claude-opus-4-6"  # what the doc uses

# COMMAND ----------

# MAGIC %md
# MAGIC ## The application: a product description generator
# MAGIC
# MAGIC In a real workshop this would be the customer's agent. Here we use a single LLM call that varies in quality based on the input query — short/vague queries produce thin descriptions, rich queries produce strong ones. That variance is what gives the judge something to score and the SMEs something to disagree about.

# COMMAND ----------

@mlflow.trace
def generate_product_description(query: str) -> str:
    """Generate a product description from a short query."""
    response = client.chat.completions.create(
        model=APP_MODEL,
        messages=[
            {"role": "system", "content": (
                "You write product descriptions for an e-commerce catalog. "
                "Keep them concise (2–4 sentences), highlight key features, "
                "and write in a tone that fits the product category."
            )},
            {"role": "user", "content": f"Write a product description for: {query}"},
        ],
        max_tokens=200,
    )
    return response.choices[0].message.content

# Smoke test
print(generate_product_description("noise-cancelling over-ear headphones, $349, 40hr battery"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1: Create the initial judge
# MAGIC
# MAGIC Start with a generic instruction. The whole point of alignment is that this baseline won't perfectly match your SMEs — and that's fine. We'll teach it.

# COMMAND ----------

from mlflow.genai.judges import make_judge
from typing import Literal

initial_judge = make_judge(
    name="product_quality",  # ⚠️ Human feedback must use this EXACT name to align
    instructions=(
        "Evaluate if the product description in {{ outputs }} "
        "is accurate and helpful for the query in {{ inputs }}. "
        "Rate as: excellent, good, fair, or poor."
    ),
    feedback_value_type=Literal["excellent", "good", "fair", "poor"],
    model=JUDGE_MODEL,
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2: Generate traces and run the initial judge
# MAGIC
# MAGIC The doc recommends at least 10 traces, 50–100 for better alignment. We'll generate 50 with a deliberate mix of query qualities so the judge produces a spread of ratings.

# COMMAND ----------

# A mix of query qualities — rich, sparse, and ambiguous — so we get rating variance
queries = [
    # Rich queries (likely to produce good descriptions)
    "noise-cancelling over-ear headphones, $349, 40hr battery, leather earcups",
    "ergonomic office chair, mesh back, adjustable lumbar, 250lb capacity, $499",
    "stainless steel chef's knife, 8 inch blade, full tang, German steel, $129",
    "merino wool base layer, 200gsm, flatlock seams, men's sizes S–XXL",
    "smart thermostat, works with Alexa and Google Home, geofencing, $229",
    "carbon fiber road bike, 56cm, Shimano 105 groupset, 18.5 lbs, $2,499",
    "compact espresso machine, 15 bar pressure, milk frother, stainless steel, $599",
    "down jacket, 800 fill, packable, water-resistant shell, women's medium",
    "4K gaming monitor, 27 inch, 144Hz, IPS panel, HDR400, $449",
    "leather messenger bag, full-grain Italian leather, fits 15 inch laptop, $279",
    # Sparse queries (likely to produce thin descriptions)
    "running shoes",
    "blender",
    "phone case",
    "desk lamp",
    "umbrella",
    "water bottle",
    "backpack",
    "kitchen towels",
    "garden hose",
    "shower curtain",
    # Ambiguous / odd queries
    "thing for kitchen, cheap",
    "best item",
    "something nice for my dad",
    "blue thing, medium size",
    "the good one",
    # More rich queries to round out to 50
    "wireless earbuds, IPX5 waterproof, 30hr case, transparency mode, $179",
    "down comforter, queen, 700 fill, all-season weight, $399",
    "induction cooktop, 30 inch, 4 burners, touch controls, $1,299",
    "leather hiking boots, waterproof, Vibram sole, men's 10, $239",
    "robot vacuum, LiDAR mapping, self-empty base, pet hair, $649",
    "espresso grinder, 40mm flat burrs, stepless adjustment, $349",
    "yoga mat, 6mm thick, natural rubber, non-slip, 72x26 inches",
    "smartwatch, GPS, heart rate, 7-day battery, swim-proof, $299",
    "cast iron skillet, 12 inch, pre-seasoned, made in USA, $89",
    "standing desk, electric, 60x30, dual motor, memory presets, $549",
    "cashmere sweater, 100% Mongolian cashmere, crew neck, men's L, $189",
    "tent, 2-person, 3-season, freestanding, 4 lbs packed, $399",
    "weighted blanket, 15 lbs, cotton, queen size, $129",
    "pour-over coffee kettle, gooseneck, 1L, temperature control, $159",
    "wireless gaming mouse, 25K DPI, 60hr battery, Hall effect switches",
    "linen sheet set, queen, 100% European flax, stone-washed, $249",
    "bluetooth speaker, IP67, 24hr battery, party pairing, $179",
    "kitchen knife block set, 6 pieces, Japanese steel, magnetic block",
    "tennis racquet, 100 sq in head, 11oz, intermediate player",
    "salt grinder, ceramic mechanism, 9 inch, beech wood, $39",
    "lawn mower, electric, self-propelled, 21 inch, 80V battery, $599",
    "humidifier, ultrasonic, 6L tank, 60hr runtime, essential oil tray",
    "winter gloves, leather, Thinsulate-lined, touchscreen compatible",
    "cookbook stand, bamboo, adjustable angle, splash-proof cover",
    "outdoor pizza oven, propane, reaches 932°F, cooks in 60 seconds",
]
assert len(queries) == 50, f"expected 50 queries, got {len(queries)}"

# COMMAND ----------

# Generate traces — each call gets auto-traced via the @mlflow.trace decorator
trace_ids = []
for q in queries:
    description = generate_product_description(q)
    trace_id = mlflow.get_last_active_trace_id()
    trace_ids.append(trace_id)

print(f"Generated {len(trace_ids)} traces")

# COMMAND ----------

from mlflow.entities import AssessmentSource, AssessmentSourceType
# Run the initial judge on each trace and log its assessment back to the trace
for trace_id in trace_ids:
    trace = mlflow.get_trace(trace_id)
    if trace is None:
        print(f"Trace {trace_id} not yet available, skipping.")
        continue
    root_span = trace.data.spans[0]
    inputs = root_span.inputs
    outputs = root_span.outputs

    judge_result = initial_judge(inputs=inputs, outputs=outputs)

    mlflow.log_feedback(
        trace_id=trace_id,
        name="product_quality",          # MUST match judge name
        value=judge_result.value,
        rationale=judge_result.rationale,
        source=AssessmentSource(
            source_type=AssessmentSourceType.LLM_JUDGE,
            source_id="llm_judge",
        ),
    )

print("Initial judge assessments logged to all traces")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3: Collect human feedback
# MAGIC
# MAGIC Two paths — pick whichever fits your workshop format.
# MAGIC
# MAGIC ### Path A — Review App (recommended for real SMEs)
# MAGIC
# MAGIC 1. Open the MLflow experiment in your workspace
# MAGIC 2. Click the **Evaluation** tab
# MAGIC 3. Review each trace and add feedback with name `product_quality` (must exactly match the judge name)
# MAGIC 4. Have multiple reviewers when possible — diversity captures more of the rubric
# MAGIC
# MAGIC ### Path B — Programmatic (this notebook)
# MAGIC
# MAGIC We'll simulate what an SME would do. The simulated labels intentionally **disagree with the initial judge** on a meaningful fraction of traces — that disagreement is exactly what SIMBA learns from.

# COMMAND ----------

from mlflow.entities import AssessmentSource, AssessmentSourceType

# Stricter rubric than the generic judge: short/vague queries get harsher ratings,
# ambiguous queries cap at "fair", and rich queries are graded on description completeness.
# This simulates a SME with a tighter quality bar than the baseline LLM judge.

def simulate_sme_label(query: str, description: str) -> tuple[str, str]:
    """Return (label, rationale) as if a SME applied a strict rubric."""
    q_lower = query.lower().strip()
    desc_len = len(description)

    # Ambiguous queries — the rubric says these can never be excellent
    ambiguous_markers = ["thing", "something", "the good one", "best item", "the one"]
    if any(m in q_lower for m in ambiguous_markers):
        if desc_len < 200:
            return ("poor", "Ambiguous query; description doesn't compensate with clarifying detail.")
        return ("fair", "Ambiguous query; description is adequate but can't be excellent without specifics.")

    # Sparse queries (1–2 words)
    if len(query.split()) <= 2:
        if desc_len < 200:
            return ("poor", "Sparse query produced a thin description with no concrete features.")
        if desc_len < 350:
            return ("fair", "Description fills in some details but inventing too much from a sparse query.")
        return ("good", "Description reasonably fleshes out a sparse query.")

    # Rich queries — rubric requires the description to mention the specific features in the query
    has_price = "$" in query
    has_size = any(m in q_lower for m in ["inch", "cm", "mm", "lb", "kg", "ml", "size"])
    mentions_price = "$" in description or "price" in description.lower()
    mentions_specs = any(m in description.lower() for m in ["inch", "cm", "mm", "lb", "kg", "feature", "spec"])

    if desc_len < 150:
        return ("poor", "Description too short to be useful for a rich query.")
    if has_price and not mentions_price:
        return ("fair", "Rich query included price but description omits it.")
    if has_size and not mentions_specs:
        return ("fair", "Rich query included specs but description doesn't reflect them.")
    if desc_len > 400:
        return ("good", "Solid description, slightly long.")
    return ("excellent", "Concise, specific, mentions the key features from the query.")

# COMMAND ----------

# Apply the simulated SME labels to all traces
for trace_id, query in zip(trace_ids, queries):
    trace = mlflow.get_trace(trace_id)
    description = trace.data.spans[0].outputs
    if isinstance(description, dict):
        description = description.get("description") or next(iter(description.values()))

    label, rationale = simulate_sme_label(query, str(description))

    mlflow.log_feedback(
        trace_id=trace_id,
        name="product_quality",  # MUST match judge name
        value=label,
        rationale=rationale,
        source=AssessmentSource(
            source_type=AssessmentSourceType.HUMAN,
            source_id="sme_simulated",
        ),
    )

print(f"Logged human feedback for {len(trace_ids)} traces")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Best practices for feedback collection (from the docs)
# MAGIC
# MAGIC - **Diverse reviewers** — multiple SMEs catch different facets of the rubric
# MAGIC - **Balanced examples** — aim for ≥30% negative labels (`poor`/`fair`); a dataset that's 90% `excellent` teaches the judge to default to `excellent`
# MAGIC - **Clear rationales** — they're not used directly by SIMBA but they're how *you* spot a bad label later
# MAGIC - **Representative samples** — cover edge cases, not just the happy path

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4: Align the judge with SIMBA

# COMMAND ----------

from mlflow.genai.judges.optimizers import SIMBAAlignmentOptimizer
import random
# Retrieve all traces in the experiment
all_traces = mlflow.search_traces(
    experiment_ids=[experiment_id],
    max_results=100,
    return_type="list",
)

# Keep only traces that have BOTH a judge assessment AND a human assessment.
# SIMBA needs the pair to learn from the disagreement.
valid_traces = []
for trace in all_traces:
    feedbacks = trace.search_assessments(name="product_quality")
    has_judge = any(f.source.source_type == "LLM_JUDGE" for f in feedbacks)
    has_human = any(f.source.source_type == "HUMAN" for f in feedbacks)
    if has_judge and has_human:
        valid_traces.append(trace)


random.seed(7)
random.shuffle(valid_traces)
split = int(len(valid_traces) * 0.75)
train_traces = valid_traces[:split]
test_traces = valid_traces[split:]
print(f"Train: {len(train_traces)}  |  Test: {len(test_traces)}")


# COMMAND ----------

import logging

# Verbose logging during the optimization run — useful in a workshop to show
# SIMBA proposing new instructions, scoring them, and iterating
logging.getLogger("mlflow.genai.judges.optimizers.simba").setLevel(logging.DEBUG)

if len(train_traces) >= 10:
    optimizer = SIMBAAlignmentOptimizer(model=JUDGE_MODEL)
    aligned_judge = initial_judge.align(train_traces, optimizer)
    print("✅ Alignment complete")
else:
    raise RuntimeError(
        f"Need at least 10 training traces for alignment, have {len(train_traces)}. "
        "Generate more traces or relax the train/test split."
    )

# COMMAND ----------

from mlflow.genai.judges.optimizers import MemAlignOptimizer

optimizer = MemAlignOptimizer(
    reflection_lm="databricks:/databricks-claude-opus-4-6",    # model that extracts guidelines from rationales
    retrieval_k=5,                     # how many episodic examples to pull at inference time
    embedding_model="databricks:/databricks-bge-large-en",  # override if not using default OpenAI embedder
)

aligned_judge = initial_judge.align(traces=train_traces, optimizer=optimizer)
print("✅ MemAlign complete")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Inspect what changed
# MAGIC
# MAGIC The aligned judge has new instructions written by SIMBA based on the disagreement patterns. Diffing them against the original is the most concrete way to show a customer what alignment *actually does*.

# COMMAND ----------

print("=" * 80)
print("ORIGINAL INSTRUCTIONS")
print("=" * 80)
print(initial_judge.instructions)
print()
print("=" * 80)
print("ALIGNED INSTRUCTIONS")
print("=" * 80)
print(aligned_judge.instructions)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5: Register the aligned judge
# MAGIC
# MAGIC Registration creates a versioned artifact tied to the experiment. From here you can call the aligned judge from any notebook or production endpoint.

# COMMAND ----------

from datetime import date

aligned_judge.register(
    experiment_id=experiment_id,
    name="product_quality_aligned"
)
print(f"Registered as 'product_quality_aligned' in experiment {experiment_id}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 6: Validate the improvement
# MAGIC
# MAGIC The numbers that matter for the customer: how much closer to the SME labels did we get? This is the held-out test set the optimizer never saw.

# COMMAND ----------

def measure_agreement(judge, traces: list) -> dict:
    """Compute agreement rate between a judge and the human labels on these traces."""
    correct = 0
    total = 0
    confusion = {}  # (human_label, judge_label) -> count

    for trace in traces:
        feedbacks = trace.search_assessments(name="product_quality")
        human_fb = next((f for f in feedbacks if f.source.source_type == "HUMAN"), None)
        if not human_fb:
            continue

        # Evaluate via trace so the judge sees inputs + outputs the same way it would in prod
        result = judge(trace=trace)
        key = (human_fb.value, result.value)
        confusion[key] = confusion.get(key, 0) + 1
        total += 1
        if result.value == human_fb.value:
            correct += 1

    return {
        "total": total,
        "agreement": correct / total if total else 0.0,
        "confusion": confusion,
    }

print("Measuring original judge agreement with SMEs...")
original_metrics = measure_agreement(initial_judge, test_traces)
print(f"  Agreement: {original_metrics['agreement']:.1%} ({original_metrics['total']} examples)")
print()
print("Measuring aligned judge agreement with SMEs...")
aligned_metrics = measure_agreement(aligned_judge, test_traces)
print(f"  Agreement: {aligned_metrics['agreement']:.1%} ({aligned_metrics['total']} examples)")
print()
improvement = aligned_metrics["agreement"] - original_metrics["agreement"]
print(f"Δ Agreement: {improvement:+.1%}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Confusion matrix (rows = human label, columns = judge label)

# COMMAND ----------

import pandas as pd

LABELS = ["excellent", "good", "fair", "poor"]

def confusion_df(confusion: dict) -> pd.DataFrame:
    df = pd.DataFrame(0, index=LABELS, columns=LABELS)
    for (human, judge), count in confusion.items():
        if human in df.index and judge in df.columns:
            df.loc[human, judge] = count
    return df

print("ORIGINAL JUDGE")
display(confusion_df(original_metrics["confusion"]))

print("\nALIGNED JUDGE")
display(confusion_df(aligned_metrics["confusion"]))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Optional: custom alignment optimizer
# MAGIC
# MAGIC SIMBA is the default and works well for most cases. If you need a specialized strategy (e.g., active learning, label-noise-aware optimization), extend `AlignmentOptimizer`:
# MAGIC
# MAGIC ```python
# MAGIC from mlflow.genai.judges.base import AlignmentOptimizer, Judge
# MAGIC from mlflow.entities.trace import Trace
# MAGIC
# MAGIC class MyCustomOptimizer(AlignmentOptimizer):
# MAGIC     def __init__(self, model: str = None, **kwargs):
# MAGIC         self.model = model
# MAGIC
# MAGIC     def align(self, judge: Judge, traces: list[Trace]) -> Judge:
# MAGIC         # 1. Extract feedback pairs from traces
# MAGIC         # 2. Analyze disagreements
# MAGIC         # 3. Generate improved instructions
# MAGIC         # 4. Return a new judge
# MAGIC         improved = self._optimize_instructions(judge.instructions, traces)
# MAGIC         return make_judge(name=judge.name, instructions=improved, model=judge.model)
# MAGIC
# MAGIC     def _optimize_instructions(self, instructions: str, traces) -> str:
# MAGIC         ...
# MAGIC ```

# COMMAND ----------

# MAGIC %md
# MAGIC ## Limitations & gotchas
# MAGIC
# MAGIC - Judge alignment **does not support agent-based judges** (those using `{{ trace }}` with MCP tools) or expectation-based evaluation. Use it with template-based judges that read `{{ inputs }}` / `{{ outputs }}`.
# MAGIC - The human feedback assessment name **must exactly match** the judge name, or SIMBA won't find the pairs.
# MAGIC - You need at least 10 traces with both assessments. 50–100 gives meaningfully better alignment.
# MAGIC - Garbage in, garbage out — if your SMEs disagree with each other more than they disagree with the baseline judge, alignment can't fix that. Run an inter-rater agreement check first.
# MAGIC
# MAGIC ## Next steps for a customer engagement
# MAGIC
# MAGIC 1. Deploy the aligned judge as a production scorer on a serving endpoint (see the monitoring notebook in this series)
# MAGIC 2. Re-run alignment quarterly as the SME rubric evolves
# MAGIC 3. Treat the aligned judge's instructions as documentation — they're the most honest version of your rubric you'll ever write down
# MAGIC
# MAGIC ## References
# MAGIC
# MAGIC - [Align judges with humans — Databricks docs](https://docs.databricks.com/aws/en/mlflow3/genai/eval-monitor/align-judges)
# MAGIC - [`make_judge()` — Custom judges](https://docs.databricks.com/aws/en/mlflow3/genai/eval-monitor/custom-judge)
# MAGIC - [Building custom LLM judges — Databricks blog](https://www.databricks.com/blog/building-custom-llm-judges-ai-agent-accuracy)