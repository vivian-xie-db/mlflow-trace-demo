# Databricks notebook source
# MAGIC %md
# MAGIC # Get started: MLflow Tracing for GenAI (Databricks Notebook)
# MAGIC
# MAGIC This quickstart helps you integrate your GenAI app with MLflow Tracing ([AWS](https://docs.databricks.com/aws/en/mlflow3/genai/tracing/) \| [Azure](https://learn.microsoft.com/en-us/azure/databricks/mlflow3/genai/tracing/) \| [GCP](https://docs.databricks.com/gcp/en/mlflow3/genai/tracing/)) if you use a Databricks notebook as your development environment. If you use a local IDE, please use the IDE quickstart ([AWS](https://docs.databricks.com/aws/en/mlflow3/genai/getting-started/tracing/tracing-ide) \| [Azure](https://learn.microsoft.com/en-us/azure/databricks/mlflow3/genai/getting-started/tracing/tracing-ide) \| [GCP](https://docs.databricks.com/gcp/en/mlflow3/genai/getting-started/tracing/tracing-ide)) instead.
# MAGIC
# MAGIC By the end of this tutorial, you will have:
# MAGIC
# MAGIC - A Databricks notebook with a linked MLflow experiment for your GenAI app
# MAGIC - A simple GenAI application instrumented with MLflow Tracing
# MAGIC - A trace from that app in your MLflow experiment
# MAGIC
# MAGIC ![Tracing UI for quickstart tutorial](https://assets.docs.databricks.com/_static/images/mlflow3-genai/new-images/trace-ide-quickstart.gif)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Environment setup
# MAGIC
# MAGIC 1. Create a new notebook ([AWS](https://docs.databricks.com/aws/en/notebooks/notebooks-manage#create-a-notebook) \| [Azure](https://learn.microsoft.com/en-us/azure/databricks/notebooks/notebooks-manage#create-a-notebook) \| [GCP](https://docs.databricks.com/gcp/en/notebooks/notebooks-manage#create-a-notebook)) in your Databricks workspace. The notebook will have a default MLflow experiment that is the container for your GenAI application. Learn more about MLflow experiments in the MLflow concepts section ([AWS](https://docs.databricks.com/aws/en/mlflow3/genai/concepts/#experiments) \| [Azure](https://learn.microsoft.com/en-us/azure/databricks/mlflow3/genai/concepts/#experiments) \| [GCP](https://docs.databricks.com/gcp/en/mlflow3/genai/concepts/#experiments)).
# MAGIC
# MAGIC 1. Install required packages:
# MAGIC
# MAGIC    - `mlflow[databricks]`: Use the latest version of MLflow to get more features and improvements.
# MAGIC    - `databricks-openai`: Install the Databricks OpenAI client to query Databricks-hosted Foundation models using the OpenAI API.

# COMMAND ----------

# MAGIC %pip install -qq --upgrade "mlflow[databricks]>=3.1.0" databricks-openai
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md
# MAGIC
# MAGIC ## Step 1: Instrument your application with tracing
# MAGIC
# MAGIC The code snippets below define a simple GenAI app that completes sentence templates using an LLM.
# MAGIC
# MAGIC First, create an OpenAI client to connect to [Databricks-hosted foundation models](/machine-learning/foundation-model-apis/supported-models.md):

# COMMAND ----------

from databricks_openai import DatabricksOpenAI

# Create an OpenAI client that is connected to Databricks-hosted LLMs
client = DatabricksOpenAI()

model_name = "databricks-claude-sonnet-4"

# COMMAND ----------

# MAGIC %md
# MAGIC Alternatively, you could use the OpenAI SDK to connect to OpenAI-hosted models:
# MAGIC
# MAGIC ```python
# MAGIC import openai
# MAGIC
# MAGIC # Ensure your OPENAI_API_KEY is set in your environment
# MAGIC # os.environ["OPENAI_API_KEY"] = "<YOUR_API_KEY>" # Uncomment and set if not globally configured
# MAGIC
# MAGIC client = openai.OpenAI()
# MAGIC
# MAGIC model_name = "gpt-4o-mini"
# MAGIC ```

# COMMAND ----------

# MAGIC %md
# MAGIC Second, define and run your application. Instrumenting the app with tracing simply uses:
# MAGIC
# MAGIC - `mlflow.openai.autolog()` ([AWS](https://docs.databricks.com/aws/en/mlflow3/genai/tracing/integrations/openai) \| [Azure](https://learn.microsoft.com/en-us/azure/databricks/mlflow3/genai/tracing/integrations/openai) \| [GCP](https://docs.databricks.com/gcp/en/mlflow3/genai/tracing/integrations/openai)): Automatic instrumentation to capture the details of the call to the OpenAI SDK
# MAGIC - `@mlflow.trace` ([AWS](https://docs.databricks.com/aws/en/mlflow3/genai/tracing/app-instrumentation/manual-tracing/) \| [Azure](https://learn.microsoft.com/en-us/azure/databricks/mlflow3/genai/tracing/app-instrumentation/manual-tracing/) \| [GCP](https://docs.databricks.com/gcp/en/mlflow3/genai/tracing/app-instrumentation/manual-tracing/)): Decorator that makes it easy to trace any Python function

# COMMAND ----------

import mlflow
import os

# Enable auto-tracing for OpenAI
mlflow.openai.autolog()

# Set up MLflow tracking to Databricks
mlflow.set_tracking_uri("databricks")
mlflow.set_experiment("/Users/wenwen.xie@databricks.com/ameren_workshop")

# Use the trace decorator to capture the application's entry point
@mlflow.trace
def my_app(input: str):
  # This call is automatically instrumented by `mlflow.openai.autolog()`
  response = client.chat.completions.create(
    model=model_name,
    temperature=0.1,
    max_tokens=200,
    messages=[
      {
        "role": "system",
        "content": "You are a helpful assistant.",
      },
      {
        "role": "user",
        "content": input,
      },
    ]
  )
  return response.choices[0].message.content

result = my_app(input="What is MLflow?")
print(result)

# COMMAND ----------

# MAGIC %md
# MAGIC For details on adding tracing to apps, see the tracing instrumentation guide ([AWS](https://docs.databricks.com/aws/en/mlflow3/genai/tracing/app-instrumentation/) \| [Azure](https://learn.microsoft.com/en-us/azure/databricks/mlflow3/genai/tracing/app-instrumentation/) \| [GCP](https://docs.databricks.com/gcp/en/mlflow3/genai/tracing/app-instrumentation/)) and the 20+ library integrations ([AWS](https://docs.databricks.com/aws/en/mlflow3/genai/tracing/integrations/) \| [Azure](https://learn.microsoft.com/en-us/azure/databricks/mlflow3/genai/tracing/integrations/) \| [GCP](https://docs.databricks.com/gcp/en/mlflow3/genai/tracing/integrations/)).

# COMMAND ----------

# MAGIC %md
# MAGIC
# MAGIC ## Step 2: View the trace in MLflow
# MAGIC
# MAGIC The trace will appear below the notebook cell.
# MAGIC
# MAGIC ![Notebook tracing UI](https://learn.microsoft.com/en-us/azure/databricks/_static/images/mlflow3-genai/quickstart/quickstart-trace.png)
# MAGIC
# MAGIC Optionally, you can go to the MLflow experiment UI to see the trace:
# MAGIC
# MAGIC 1. Click the experiments icon ![Experiments icon.](https://learn.microsoft.com/en-us/azure/databricks/_static/images/product-icons/BeakerIcon.svg) on the right sidebar.
# MAGIC 1. Click the open icon ![New window icon.](https://learn.microsoft.com/en-us/azure/databricks/_static/images/product-icons/NewWindowIcon.svg) next to experiment runs.
# MAGIC 1. The generated trace appears in the **Traces** tab.
# MAGIC 1. Click the trace to view its details.

# COMMAND ----------

# MAGIC %md
# MAGIC ### Understand the trace
# MAGIC
# MAGIC The trace you just created shows:
# MAGIC
# MAGIC - **Root span**: Represents the inputs to the `my_app(...)` function
# MAGIC   - **Child span**: Represents the OpenAI completion request
# MAGIC - **Attributes**: Contains metadata like model name, token counts, and timing information
# MAGIC - **Inputs**: The messages sent to the model
# MAGIC - **Outputs**: The response received from the model
# MAGIC
# MAGIC This simple trace already provides valuable insights into your application's behavior, such as:
# MAGIC
# MAGIC - What was asked
# MAGIC - What response was generated
# MAGIC - How long the request took
# MAGIC - How many tokens were used (affecting cost)
# MAGIC
# MAGIC For more complex applications like RAG systems or multi-step agents, MLflow Tracing provides even more value by revealing the inner workings of each component and step.

# COMMAND ----------

# MAGIC %md
# MAGIC
# MAGIC ## Next steps
# MAGIC
# MAGIC - MLflow Tracing guide ([AWS](https://docs.databricks.com/aws/en/mlflow3/genai/tracing/) \| [Azure](https://learn.microsoft.com/en-us/azure/databricks/mlflow3/genai/tracing/) \| [GCP](https://docs.databricks.com/gcp/en/mlflow3/genai/tracing/)) - Start here for more in-depth learning about MLflow Tracing
# MAGIC - MLflow Tracing integrations ([AWS](https://docs.databricks.com/aws/en/mlflow3/genai/tracing/integrations/) \| [Azure](https://learn.microsoft.com/en-us/azure/databricks/mlflow3/genai/tracing/integrations/) \| [GCP](https://docs.databricks.com/gcp/en/mlflow3/genai/tracing/integrations/)) - 20+ libraries with automatic tracing integrations
# MAGIC - Tracing concepts ([AWS](https://docs.databricks.com/aws/en/mlflow3/genai/tracing/tracing-101) \| [Azure](https://learn.microsoft.com/en-us/azure/databricks/mlflow3/genai/tracing/tracing-101) \| [GCP](https://docs.databricks.com/gcp/en/mlflow3/genai/tracing/tracing-101)) - Understand the fundamentals of MLflow Tracing