# Databricks Free Edition compute spike

Databricks Free Edition supports serverless compute only. A workspace gets up to five concurrent job tasks per account, and custom compute configurations are unavailable. Free Edition applies a fair-use quota without a published runtime budget. Exceeding it can suspend compute for the rest of the day or, in extreme cases, the rest of the month. Outbound internet access is limited to trusted domains. Keep smoke jobs small and use preinstalled dependencies. [Free Edition limitations](https://docs.databricks.com/aws/en/getting-started/free-edition-limitations)

Serverless Lakeflow Jobs supports Python script tasks, including Spark DataFrame and SQL workloads through Spark Connect. Use absolute paths for workspace files and accessible data paths such as Unity Catalog volumes. [Serverless jobs](https://docs.databricks.com/aws/en/jobs/run-serverless-jobs) · [Serverless limitations](https://docs.databricks.com/aws/en/compute/serverless/limitations)

## Submission and artifacts

Use a one-time Jobs API 2.2 run with one `spark_python_task`. The task uses `source: WORKSPACE`, shares an `environment_key` with the serverless environment spec, and runs an absolute Python file under the configured Workspace root. The adapter submits without a saved job or classic cluster configuration. Jobs API 2.2 is the version documented for this payload. [Submit a one-time run](https://docs.databricks.com/api/workspace/jobs/submit)

Stage the Python source before submitting, and keep it unchanged until the run completes. Resolve input and output paths to Databricks-accessible storage before passing the argument list. Local Run worktree staging and Databricks release automation belong to separate integration work.

The adapter retries transient REST failures using a bounded attempt count, a per-request timeout, and a stable submission idempotency token. It polls the parent run and uses the individual Python task run ID to collect stdout and stderr. A successful script must emit a line with the prefix `DATAOPS_SPARK_METRICS=` followed by a compact JSON object. That record becomes the metrics artifact. Databricks returns up to the last 5 MB of task logs, so emit the metrics line near the end of the script and use external storage for larger artifacts. [Get run](https://docs.databricks.com/api/workspace/jobs/getrun) · [Get task output](https://docs.databricks.com/api/workspace/jobs/getrunoutput)

Cancellation is asynchronous. The adapter waits for the run to reach a terminal state before collecting the available task output and deleting the run record. The caller owns any staged source and data. Submit a new Run identity for a fresh execution after deletion. [Cancel run](https://docs.databricks.com/api/workspace/jobs/cancelrun) · [Delete run](https://docs.databricks.com/api/workspace/jobs/deleterun)

## Verification

Run the contract suite from the repository checkout.

```bash
uv run pytest tests/test_databricks_spark.py -q -rs
```

The fake server checks authenticated HTTP requests, retries and cleanup, and enforces fewer than five seconds for 500 successful loopback polls. The timer excludes submit, teardown and server startup. It measures the local client path.

The full suite includes a live smoke when `DATABRICKS_HOST` and `DATABRICKS_TOKEN` are present. Run it directly with `uv run pytest tests/test_databricks_spark_live.py -q -rs`. The credential must allow staging a file under `/Shared` and submitting, reading, cancelling and deleting runs. The smoke stages a unique Python file, runs a Spark SQL aggregation with eight rows and a sum of 28, collects logs and metrics, and attempts to delete both the run and the staged file even on failure. Without both credentials, pytest reports the live case as skipped and the local fake is the PR gate.

The compute and quota findings come from the official documentation. The live release workflow and Free Edition release acceptance belong to C2 in [#40](https://github.com/sunnyday9/dataops-harness/issues/40).
