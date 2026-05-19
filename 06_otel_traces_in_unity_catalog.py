# Databricks notebook source
# MAGIC %md
# MAGIC # Storing OpenTelemetry Traces in Unity Catalog
# MAGIC
# MAGIC By default, MLflow stores traces in the MLflow control plane, organized by experiment. **Binding an experiment to a Unity Catalog trace location** routes those traces into Delta tables in your catalog instead. Why bother:
# MAGIC
# MAGIC - **UC governance** — access via catalog/schema/table permissions, not experiment-level ACLs
# MAGIC - **Long-term retention** — Delta-backed storage, query in SQL, materialize incrementally for scale
# MAGIC - **External compatibility** — trace IDs use URI format (`trace:/<catalog>.<schema>/<uuid>`) instead of the internal `tr-<uuid>` shape, so third-party tools work
# MAGIC - **OTel-native** — schema follows OpenTelemetry semantic conventions, so spans from any OTel SDK (Python, Java, Go, .NET) can be POSTed to the same tables
# MAGIC
# MAGIC This notebook walks through the full setup: create the experiment with a UC trace location, ingest traces from three sources (MLflow SDK, Model Serving, a raw OTel client), grant permissions, query via both Python and SQL, and turn on production monitoring.
# MAGIC
# MAGIC ### Preview status
# MAGIC
# MAGIC This feature is in **Public Preview**. A workspace admin must enable **"OpenTelemetry on Databricks"** and **"Variant Shredding for Optimized Read Performance on Semi-Structured Data"** in the Previews page before any of this works.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Prerequisites checklist
# MAGIC
# MAGIC - [ ] Unity Catalog-enabled workspace
# MAGIC - [ ] "OpenTelemetry on Databricks" preview enabled (admin)
# MAGIC - [ ] "Variant Shredding for Optimized Read Performance on Semi-Structured Data" preview enabled (admin)
# MAGIC - [ ] Permissions to create catalogs and schemas in Unity Catalog
# MAGIC - [ ] A Databricks SQL warehouse you have `CAN USE` on — copy the warehouse ID
# MAGIC - [ ] Workspace in a supported region

# COMMAND ----------

# MAGIC %pip install mlflow --upgrade databricks-sdk[openai] opentelemetry-exporter-otlp-proto-http
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1: Set up the catalog and schema
# MAGIC
# MAGIC The four OTel tables are created automatically when you bind an experiment, but the catalog and schema must already exist. Skip this if you already have a UC schema you want to use.

# COMMAND ----------

# Replace with your own values
CATALOG = "main"
SCHEMA = "wenwen_xie"
TABLE_PREFIX = "otel"           # all four trace tables will be prefixed with this
SQL_WAREHOUSE_ID = "30d6e63b35f828c5"  # paste the warehouse ID from your workspace
EXPERIMENT_NAME = "/Users/wenwen.xie@databricks.com/OTEL"

# COMMAND ----------

# MAGIC %sql
# MAGIC -- Create the schema if it doesn't exist
# MAGIC -- Note: cannot be a default-storage catalog and cannot sit behind Private Link
# MAGIC CREATE SCHEMA IF NOT EXISTS main.wenwen_xie
# MAGIC COMMENT 'UC trace location for MLflow OTel traces — demo';

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2: Bind the experiment to the UC trace location
# MAGIC
# MAGIC `mlflow.set_experiment(...)` is an upsert. Pass a `UnityCatalog` trace location on first creation to bind the experiment. **Once bound, the binding can't be changed** — you'd have to create a new experiment. Multiple experiments *can* share the same UC trace location.

# COMMAND ----------

import os
import mlflow

from mlflow.entities.trace_location import UnityCatalog

mlflow.set_tracking_uri("databricks")

# Required for trace search/load against UC trace tables
os.environ["MLFLOW_TRACING_SQL_WAREHOUSE_ID"] = SQL_WAREHOUSE_ID

experiment = mlflow.set_experiment(
    experiment_name=EXPERIMENT_NAME,
    trace_location=UnityCatalog(
        catalog_name=CATALOG,
        schema_name=SCHEMA,
        table_prefix=TABLE_PREFIX,  # defaults to experiment id if omitted
    ),
)

print(f"Experiment ID:           {experiment.experiment_id}")
print(f"Spans table:             {experiment.trace_location.full_otel_spans_table_name}")
print(f"Experiment URL:          {experiment.artifact_location}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3: Verify the four tables exist
# MAGIC
# MAGIC Binding creates four tables in the schema:
# MAGIC
# MAGIC | Table | What it holds |
# MAGIC |---|---|
# MAGIC | `<prefix>_otel_spans` | Spans (the heart of every trace) |
# MAGIC | `<prefix>_otel_logs` | MLflow metadata, tags, assessments, run links — as OTel log records |
# MAGIC | `<prefix>_otel_metrics` | OTel metrics emitted alongside traces |
# MAGIC | `<prefix>_otel_annotations` | Annotations / review-app inputs |

# COMMAND ----------

# MAGIC %sql
# MAGIC SHOW TABLES IN main.wenwen_xie LIKE 'OTEL_otel_*';

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4: Grant permissions
# MAGIC
# MAGIC ⚠️ **`ALL_PRIVILEGES` is not sufficient.** You must explicitly grant `MODIFY` and `SELECT` on each trace table, plus `USE_CATALOG` and `USE_SCHEMA` upstream.

# COMMAND ----------

# MAGIC %sql
# MAGIC -- Replace `agent_writers` and `agent_readers` with your actual groups / service principals
# MAGIC
# MAGIC -- Upstream perms
# MAGIC GRANT USE_CATALOG ON CATALOG main TO `agent_writers`;
# MAGIC GRANT USE_SCHEMA ON SCHEMA main.wenwen_xie TO `agent_writers`;
# MAGIC
# MAGIC -- Write permissions — every agent / service principal that emits traces needs MODIFY + SELECT
# MAGIC GRANT MODIFY, SELECT ON TABLE main.wenwen_xie.OTEL_otel_spans       TO `agent_writers`;
# MAGIC GRANT MODIFY, SELECT ON TABLE main.wenwen_xie.OTEL_otel_logs        TO `agent_writers`;
# MAGIC GRANT MODIFY, SELECT ON TABLE main.wenwen_xie.OTEL_otel_metrics     TO `agent_writers`;
# MAGIC GRANT MODIFY, SELECT ON TABLE main.wenwen_xie.OTEL_otel_annotations TO `agent_writers`;
# MAGIC
# MAGIC -- Read-only access for analysts who query traces but don't ingest
# MAGIC GRANT USE_CATALOG ON CATALOG main TO `agent_readers`;
# MAGIC GRANT USE_SCHEMA ON SCHEMA main.wenwen_xie TO `agent_readers`;
# MAGIC GRANT SELECT ON TABLE main.wenwen_xie.OTEL_otel_spans       TO `agent_readers`;
# MAGIC GRANT SELECT ON TABLE main.wenwen_xie.OTEL_otel_logs        TO `agent_readers`;
# MAGIC GRANT SELECT ON TABLE main.wenwen_xie.OTEL_otel_metrics     TO `agent_readers`;
# MAGIC GRANT SELECT ON TABLE main.wenwen_xie.OTEL_otel_annotations TO `agent_readers`;

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5: Log traces from the MLflow SDK
# MAGIC
# MAGIC Same `@mlflow.trace` decorator you'd use against the control plane — the only difference is where the spans land.

# COMMAND ----------

from databricks.sdk import WorkspaceClient
import mlflow
w = WorkspaceClient()
client = w.serving_endpoints.get_open_ai_client()
APP_MODEL = "databricks-claude-sonnet-4-5"

@mlflow.trace(span_type="AGENT")
def support_agent(question: str) -> str:
    """A two-step agent so we get a real span tree, not just a single leaf."""
    with mlflow.start_span(name="classify_intent") as span:
        span.set_inputs({"question": question})
        intent_resp = client.chat.completions.create(
            model=APP_MODEL,
            messages=[
                {"role": "system", "content": "Classify the user's intent in one word: billing, technical, account, or other."},
                {"role": "user", "content": question},
            ],
            max_tokens=10,
        )
        intent = intent_resp.choices[0].message.content.strip().lower()
        span.set_outputs({"intent": intent})

    with mlflow.start_span(name="answer") as span:
        answer_resp = client.chat.completions.create(
            model=APP_MODEL,
            messages=[
                {"role": "system", "content": f"You are a {intent} support specialist. Be helpful and concise."},
                {"role": "user", "content": question},
            ],
            max_tokens=200,
        )
        answer = answer_resp.choices[0].message.content
        span.set_outputs({"answer": answer})

    return answer

# Generate a few traces
test_questions = [
    "My invoice is double what it was last month — why?",
    "Why does the export button do nothing when I click it?",
    "How do I add a teammate to my workspace?",
    "Can I get a free trial extension?",
    "The dashboard is loading really slowly today.",
]

for q in test_questions:
    answer = support_agent(q)
    trace_id = mlflow.get_last_active_trace_id()
    print(f"trace_id={trace_id}")

print(f"\n✅ Logged {len(test_questions)} traces to UC")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Trace ID format
# MAGIC
# MAGIC UC-backed traces use a URI format: `trace:/<catalog>.<schema>/<uuid>`. Compare to control-plane traces, which are `tr-<uuid>`. The URI format is what third-party OTel tools expect, and it's how `mlflow.get_trace()` resolves traces across multiple UC locations.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 6: Ingest from a third-party OTel client
# MAGIC
# MAGIC When the workload emitting traces isn't Python — Java, Go, .NET, or even another Python framework like Langfuse or LangSmith — POST OTLP spans to the Databricks endpoint with two key headers:
# MAGIC
# MAGIC - `Authorization: Bearer <token>`
# MAGIC - `X-Databricks-UC-Table-Name: <catalog>.<schema>.<prefix>_otel_spans` (note: points at the spans table specifically)

# COMMAND ----------

from opentelemetry import trace as otel_trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

WORKSPACE_HOST = w.config.host
try:
    TOKEN = w.config.token or dbutils.notebook.entry_point.getDbutils().notebook().getContext().apiToken().get()
except Exception:
    pass

otlp_exporter = OTLPSpanExporter(
    endpoint=f"{WORKSPACE_HOST}/api/2.0/otel/v1/traces",
    headers={
        "content-type": "application/x-protobuf",
        "X-Databricks-UC-Table-Name": f"{CATALOG}.{SCHEMA}.{TABLE_PREFIX}_otel_spans",
        "Authorization": f"Bearer {TOKEN}",
    },
)

provider = TracerProvider()
provider.add_span_processor(BatchSpanProcessor(otlp_exporter))
tracer = otel_trace.get_tracer("external-agent")

# COMMAND ----------

import json

def external_service_call(query: str) -> str:
    """Simulates a non-MLflow service emitting OTel spans toward Databricks."""
    with tracer.start_as_current_span("agent-run") as root:
        root.set_attribute("mlflow.trace.session", "external-demo-001")

        with tracer.start_as_current_span("chat") as llm_span:
            messages = [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": query},
            ]
            response = client.chat.completions.create(model=APP_MODEL, messages=messages)
            answer = response.choices[0].message.content

            # GenAI semconv attributes — drives the rich rendering in the MLflow UI
            llm_span.set_attribute("gen_ai.operation.name", "chat")
            llm_span.set_attribute("gen_ai.request.model", APP_MODEL)
            llm_span.set_attribute("gen_ai.input.messages", json.dumps(messages))
            llm_span.set_attribute("gen_ai.output.messages",
                                   json.dumps([{"role": "assistant", "content": answer}]))
            if response.usage:
                llm_span.set_attribute("gen_ai.usage.input_tokens", response.usage.prompt_tokens)
                llm_span.set_attribute("gen_ai.usage.output_tokens", response.usage.completion_tokens)
            return answer

print(external_service_call("What is Unity Catalog?"))
provider.force_flush()  # ensure the spans get to UC before we move on

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 7: Ingest from a Model Serving endpoint
# MAGIC
# MAGIC When your agent is deployed to Mosaic AI Model Serving, you don't configure trace exporters in code — you point the serving endpoint at the experiment via an environment variable. The endpoint inherits the experiment's UC trace location automatically.
# MAGIC
# MAGIC In the **Model Serving endpoint configuration**, add an environment variable:
# MAGIC
# MAGIC | Name | Value |
# MAGIC |---|---|
# MAGIC | `MLFLOW_EXPERIMENT_ID` | the experiment ID from Step 2 |
# MAGIC
# MAGIC From then on, every request to the endpoint produces a trace that lands in your UC tables. No code changes needed in the served model.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 8: View traces in the UI
# MAGIC
# MAGIC 1. Open **Experiments** in the workspace
# MAGIC 2. Find `/Shared/uc-otel-traces-demo`
# MAGIC 3. Click the **Traces** tab
# MAGIC 4. Pick a SQL warehouse from the dropdown when prompted — UC-backed trace retrieval runs SQL under the hood, so it needs a warehouse

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 9: Query traces — Python SDK
# MAGIC
# MAGIC `mlflow.search_traces` accepts a `locations` argument that takes either an experiment ID or a `catalog.schema` reference. The SQL warehouse env var must be set.

# COMMAND ----------

# Search by location (catalog.schema)
traces = mlflow.search_traces(
    locations=["1130818951668004"],
    filter_string="trace.status = 'OK'",
    order_by=["timestamp_ms DESC"],
    max_results=10,
    include_spans=False,
)
display(traces)

# COMMAND ----------

# Load a single trace by URI-format ID
sample_trace_uri = traces["trace_id"].iloc[0]
loaded = mlflow.get_trace(trace_id=sample_trace_uri)
print(loaded)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 11: Enable production monitoring on UC traces
# MAGIC
# MAGIC To run scorers continuously against UC-backed traces, the monitoring job needs to know which SQL warehouse to use. Set this once per experiment.

# COMMAND ----------

from mlflow.tracing import set_databricks_monitoring_sql_warehouse_id

set_databricks_monitoring_sql_warehouse_id(
    sql_warehouse_id=SQL_WAREHOUSE_ID,
    experiment_id="1130818951668004",  # optional — defaults to active experiment
)
print("✅ Monitoring SQL warehouse set")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Required workspace-level permissions for monitoring
# MAGIC
# MAGIC - `CAN USE` on the SQL warehouse
# MAGIC - `CAN EDIT` on the MLflow experiment
# MAGIC - Permission on the monitoring job (auto-granted when you register the first scorer)
# MAGIC
# MAGIC The monitoring job runs as the **identity of the user who registered the first scorer** on the experiment. That user's permissions determine what the monitoring job can access. Pick this user deliberately — usually a service principal with explicit `MODIFY` + `SELECT` on the UC trace tables.
# MAGIC
# MAGIC Alternative: set the `MLFLOW_TRACING_SQL_WAREHOUSE_ID` environment variable before kicking off monitoring instead of calling the function above. If you skip both, monitoring jobs fail with: *"the `mlflow.monitoring.sqlWarehouseId` experiment tag is missing"*.

# COMMAND ----------

# MAGIC %md
# MAGIC Turn on predictive optimization on the schema so Databricks handles ongoing maintenance for you:
# MAGIC
# MAGIC ```sql
# MAGIC ALTER SCHEMA main.mlflow_otel_traces ENABLE PREDICTIVE OPTIMIZATION;
# MAGIC ```
# MAGIC
# MAGIC Above ~2 TB, also consider **incrementally materializing** the SQL views into your own dashboard tables instead of querying the views directly.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Limitations to know up front
# MAGIC
# MAGIC - **Trace ingestion rate cap:** 200 traces/sec per workspace, 100 MB/sec per table. Contact your Databricks account team for higher limits.
# MAGIC - **One-way binding:** an experiment can only be bound to a UC trace location **at creation time**, and the binding can't be changed afterward. Plan the schema up front.
# MAGIC - **No individual trace delete:** to remove a trace, you `DELETE` rows from the underlying tables in SQL. The MLflow UI/API can't delete UC-backed traces individually.
# MAGIC - **Not compatible with Knowledge Assistant or Supervisor Agent** today.
# MAGIC - **MLflow MCP server** doesn't support UC-backed traces yet.
# MAGIC - **No default-storage catalogs** and **no Private Link-protected storage** yet.
# MAGIC
# MAGIC These last two are the most common blockers in regulated-customer engagements — verify the workspace networking/storage setup before promising a UC trace deployment.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Mental model for customer conversations
# MAGIC
# MAGIC | Pattern | Use when |
# MAGIC |---|---|
# MAGIC | **Control plane traces** (default) | Dev/exploration, small volume, single team, experiment-level ACLs are fine |
# MAGIC | **UC trace location** (this notebook) | Production agents, multi-team or multi-experiment access, SQL analytics, retention >90 days, OTLP ingestion from non-Python services |
# MAGIC | **Dual export** (see the companion OTel notebook) | Migration from a third-party observability platform, or shared traces across Databricks + Datadog/Grafana |
# MAGIC
# MAGIC The decision usually comes down to two questions: *does the customer need SQL access to traces?* and *do they have traces coming from outside Python?* Either answer of "yes" tips toward UC.

# COMMAND ----------

# MAGIC %md
# MAGIC ## References
# MAGIC
# MAGIC - [Store OpenTelemetry traces in Unity Catalog — Databricks docs](https://docs.databricks.com/aws/en/mlflow3/genai/tracing/trace-unity-catalog)
# MAGIC - [Query MLflow traces using Databricks SQL](https://docs.databricks.com/aws/en/mlflow3/genai/tracing/observe-with-traces/query-dbsql)
# MAGIC - [Search for traces by OTel span attributes](https://docs.databricks.com/aws/en/mlflow3/genai/tracing/third-party/otel-span-attributes#search-for-traces-by-otel-span-attributes)
# MAGIC - [Migrate experiment traces to Unity Catalog](https://docs.databricks.com/aws/en/mlflow3/genai/tracing/migrate-traces-to-uc)
# MAGIC - [Production monitoring](https://docs.databricks.com/aws/en/mlflow3/genai/eval-monitor/production-monitoring)