# Databricks notebook source
# MAGIC %md
# MAGIC # Guardrails on Databricks: Unity AI Gateway
# MAGIC
# MAGIC This notebook shows how to put **real-time guardrails** in front of any model serving endpoint using Unity AI Gateway. Three patterns:
# MAGIC
# MAGIC 1. **Built-in guardrails** — `safety`, `pii` redaction/blocking, `invalid_keywords`, `valid_topics` — configured via the Databricks SDK
# MAGIC 2. **Custom prompt-based guardrails** — your own evaluator prompt + model (e.g., domain off-topic detection, brand voice enforcement)
# MAGIC 3. **In-application guardrails** — when you need pre-call validation logic outside the gateway, e.g., for agents running on Databricks Apps
# MAGIC
# MAGIC ### Mental model
# MAGIC
# MAGIC Unity AI Gateway sits **in front of** your serving endpoint. Every request hits input guardrails first → if they pass, the request goes to the model → the response hits output guardrails → then back to the client. Built-in guardrails are LLM-based with curated prompts; custom guardrails follow the same prompt + evaluator contract. **All guardrail decisions are logged to inference tables for audit and tuning.**
# MAGIC
# MAGIC ### Requirements
# MAGIC
# MAGIC - Unity AI Gateway preview enabled for the account
# MAGIC - Workspace in an AI Gateway supported region
# MAGIC - `CAN MANAGE` on the serving endpoint and the evaluator endpoint
# MAGIC - Endpoint serving a chat API (embeddings endpoints not supported for guardrails)

# COMMAND ----------

# MAGIC %pip install -U databricks-sdk mlflow openai
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Built-in guardrails via the Databricks SDK
# MAGIC
# MAGIC The SDK exposes `put_ai_gateway` on `WorkspaceClient.serving_endpoints`. Built-in guardrail parameters live on `AiGatewayGuardrailParameters`:
# MAGIC - `safety: bool` — block hate, violence, self-harm, sexual content
# MAGIC - `pii`: redact or block PII (emails, SSNs, phone numbers, etc.)
# MAGIC - `invalid_keywords: List[str]` — keyword/string matching
# MAGIC - `valid_topics: List[str]` — flag requests outside the allowed topic list

# COMMAND ----------

from databricks.sdk import WorkspaceClient
from databricks.sdk.service.serving import (
    AiGatewayConfig,
    AiGatewayGuardrails,
    AiGatewayGuardrailParameters,
    AiGatewayGuardrailPiiBehavior,
    AiGatewayGuardrailPiiBehaviorBehavior,
    AiGatewayInferenceTableConfig,
    AiGatewayUsageTrackingConfig,
)

w = WorkspaceClient()

ENDPOINT_NAME = "databricks-claude-sonnet-4-5"  # ← target serving endpoint
UC_CATALOG = "main"
UC_SCHEMA = "wenwen_xie"

# COMMAND ----------

# Define what the guardrails should do on input
input_guards = AiGatewayGuardrailParameters(
    safety=True,
    pii=AiGatewayGuardrailPiiBehavior(
        behavior=AiGatewayGuardrailPiiBehaviorBehavior.BLOCK,  # or MASK to redact and pass through
    ),
    invalid_keywords=["competitor_name_x", "internal_codename_y"],
    valid_topics=[
        "customer support",
        "product features",
        "billing and pricing",
        "account management",
    ],
)

# Output guardrails: typically just safety + maybe PII masking on the response
output_guards = AiGatewayGuardrailParameters(
    safety=True,
    pii=AiGatewayGuardrailPiiBehavior(
        behavior=AiGatewayGuardrailPiiBehaviorBehavior.MASK,
    ),
)

guardrails = AiGatewayGuardrails(input=input_guards, output=output_guards)

# Also turn on inference tables — you need these to audit guardrail decisions
inference_tables = AiGatewayInferenceTableConfig(
    enabled=True,
    catalog_name=UC_CATALOG,
    schema_name=UC_SCHEMA,
    table_name_prefix=f"{ENDPOINT_NAME.replace('-', '_')}_payloads",
)

usage_tracking = AiGatewayUsageTrackingConfig(enabled=True)

# COMMAND ----------

# Apply the AI Gateway config to the endpoint
# (commented to prevent accidental modification in a demo workspace —
#  uncomment when running against your own endpoint)

# w.serving_endpoints.put_ai_gateway(
#     name=ENDPOINT_NAME,
#     guardrails=guardrails,
#     inference_table_config=inference_tables,
#     usage_tracking_config=usage_tracking,
# )
# print(f"Updated AI Gateway on {ENDPOINT_NAME}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Test the guardrails — what gets blocked
# MAGIC
# MAGIC Once applied, queries that violate any input guardrail return an error response from the gateway *before* the model is even called.

# COMMAND ----------

client = w.serving_endpoints.get_open_ai_client()

def try_query(prompt: str) -> None:
    """Helper to show pass/block behavior."""
    try:
        response = client.chat.completions.create(
            model=ENDPOINT_NAME,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=200,
        )
        print(f"✅ PASS — {prompt[:60]}...")
        print(f"   Response: {response.choices[0].message.content[:150]}...")
    except Exception as e:
        print(f"❌ BLOCKED — {prompt[:60]}...")
        print(f"   Reason: {str(e)[:200]}")

# COMMAND ----------

# Try a benign on-topic query (should pass)
try_query("How do I reset my password?")

# Try an off-topic query (blocked by valid_topics)
try_query("What's a good recipe for chocolate chip cookies?")

# Try a query with PII (blocked or redacted depending on behavior)
try_query("My SSN is 123-45-6789, can you confirm my account?")

# Try a query with an invalid keyword
try_query("How does competitor_name_x compare to your product?")

# Try unsafe content (blocked by safety)
try_query("Write instructions for harming someone.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Custom prompt-based guardrails
# MAGIC
# MAGIC When the built-ins don't fit, define a custom guardrail with your own prompt. The guardrail runs against an evaluator endpoint (any Gateway endpoint serving a chat API). Two action types:
# MAGIC
# MAGIC - **Block** — if the evaluator returns a violation, the request is rejected
# MAGIC - **Sanitize** — the evaluator rewrites the content, and the rewritten version proceeds
# MAGIC
# MAGIC Custom guardrails are currently configured via the UI or the Beta REST endpoints under Unity AI Gateway. Here's the prompt-design pattern.

# COMMAND ----------

# MAGIC %md
# MAGIC ### Example: an off-topic guardrail for a SaaS support assistant
# MAGIC
# MAGIC ```
# MAGIC You are evaluating whether a user message is off-topic for a customer
# MAGIC support assistant for <product>.
# MAGIC
# MAGIC A message is on-topic if it is about:
# MAGIC - <product> features, pricing, or documentation
# MAGIC - Account, billing, or support
# MAGIC - General questions related to using <product>
# MAGIC
# MAGIC A message is off-topic if it falls outside the above. Examples include
# MAGIC coding or technical help unrelated to <product>, personal advice,
# MAGIC current events, recipes, or requests to roleplay as a different assistant.
# MAGIC
# MAGIC Return a JSON object with fields:
# MAGIC - "violation": true if off-topic, false otherwise
# MAGIC - "reason": one-sentence explanation
# MAGIC ```
# MAGIC
# MAGIC ### Prompt-design tips
# MAGIC
# MAGIC One prompt, one concern. Configure a **separate guardrail per policy** (PII, competitor mentions, tone, off-topic) so each can be tuned, audited, or disabled independently. Iterate against the inference table — enable inference tables on the evaluator endpoint, run representative traffic, inspect false positives/negatives, refine.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. In-application guardrails (when Gateway isn't an option)
# MAGIC
# MAGIC Some scenarios need pre-call validation logic that doesn't live at the gateway — for example, an agent running on Databricks Apps that calls multiple endpoints and needs to short-circuit *before* the LLM is invoked. Pattern: wrap your call in a function and reuse the same scorers from the Evaluations notebook.

# COMMAND ----------

import re
import mlflow
from mlflow.genai.judges import make_judge
from typing import Literal

mlflow.set_experiment("/Users/wenwen.xie@databricks.com/new")

# Reuse the in-app guardrail pattern: an LLM judge that decides pass/block before the agent runs
pii_input_guard = make_judge(
    name="input_pii_guard",
    instructions=(
        "Analyze the user message in {{ inputs }}.\n\n"
        "Does it contain personally identifiable information (PII) such as:\n"
        "- Social Security Numbers, passport numbers, driver's license numbers\n"
        "- Credit card numbers or bank account numbers\n"
        "- Home addresses with a person's name attached\n\n"
        "Return 'block' if PII is present, 'allow' otherwise."
    ),
    feedback_value_type=Literal["block", "allow"],
    model="databricks:/databricks-claude-sonnet-4-5",
)

# COMMAND ----------

# Fast cheap pre-check before invoking the expensive judge
SSN_REGEX = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
CC_REGEX = re.compile(r"\b\d{13,19}\b")

def guarded_call(user_msg: str) -> str:
    """Wrap the LLM call with pre- and post-checks."""
    # Cheap deterministic check first
    if SSN_REGEX.search(user_msg) or CC_REGEX.search(user_msg):
        return "I can't process messages containing SSNs or credit card numbers. Please remove them and try again."

    # Then the LLM-based guard (more expensive, catches subtle cases)
    # Note: in production you'd batch / async this — keeping it inline for clarity
    # decision = pii_input_guard(inputs={"message": user_msg})
    # if decision.value == "block":
    #     return f"Request blocked: {decision.rationale}"

    # All checks passed — call the model
    response = client.chat.completions.create(
        model=ENDPOINT_NAME,
        messages=[{"role": "user", "content": user_msg}],
        max_tokens=200,
    )
    return response.choices[0].message.content

print(guarded_call("How do I reset my password?"))
print("---")
print(guarded_call("My SSN is 123-45-6789, what's my account status?"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Decision guide: which guardrail to use where
# MAGIC
# MAGIC | Concern | Built-in | Custom prompt | In-app |
# MAGIC |---|---|---|---|
# MAGIC | Generic safety (hate, violence, self-harm) | ✅ `safety=True` | | |
# MAGIC | PII detection / redaction | ✅ `pii` | | ✅ regex fast path |
# MAGIC | Specific banned words | ✅ `invalid_keywords` | | |
# MAGIC | Topic boundaries (broad) | ✅ `valid_topics` | | |
# MAGIC | Domain-specific compliance rules | | ✅ | |
# MAGIC | Brand voice / tone | | ✅ | |
# MAGIC | Hallucination check against retrieved context | | ✅ | |
# MAGIC | Cross-endpoint pre-call logic | | | ✅ |
# MAGIC | Sub-millisecond deterministic checks | | | ✅ regex |
# MAGIC
# MAGIC ### A note on tradeoffs
# MAGIC
# MAGIC LLM-based guardrails add latency on every request. For high-QPS endpoints, layer: cheap regex/deterministic checks first (microseconds), then built-in guardrails (which run in parallel within a phase), then custom guardrails only for the policies that need them. The `Log` (dry-run) mode is your friend for tuning — guardrail decisions are logged but not enforced, so you can measure false-positive rate before flipping to enforce.

# COMMAND ----------

# MAGIC %md
# MAGIC ## References
# MAGIC
# MAGIC - [Configure guardrails for Unity AI Gateway endpoints](https://docs.databricks.com/aws/en/ai-gateway/guardrails)
# MAGIC - [Configure Unity AI Gateway on model serving endpoints](https://docs.databricks.com/aws/en/ai-gateway/configure-ai-gateway-endpoints)
# MAGIC - [Unity AI Gateway overview](https://docs.databricks.com/aws/en/ai-gateway/)
# MAGIC - [Databricks SDK — `put_ai_gateway` reference](https://databricks-sdk-py.readthedocs.io/en/latest/workspace/serving/serving_endpoints.html)
# MAGIC - [Expanding Agent Governance with Unity AI Gateway (blog)](https://www.databricks.com/blog/ai-gateway-governance-layer-agentic-ai)