#!/usr/bin/env python3
"""Real PySpark workload used by the Kubernetes RemoteSpark kind live gate."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path


def _write_metrics(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--mode", choices=("success", "cancel", "timeout"), required=True)
    parser.add_argument("--hold-seconds", type=float, default=120.0)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    print(f"KIND_SPARK_SCRIPT_START mode={args.mode}", flush=True)

    from pyspark.sql import SparkSession

    spark = (
        SparkSession.builder.master("local[1]")
        .appName(f"dataops-kind-spark-{args.mode}")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "1")
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.warehouse.dir", "/tmp/spark-warehouse")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    try:
        sales = (
            spark.read.option("header", "true")
            .option("inferSchema", "true")
            .csv(args.input)
        )
        input_rows = int(sales.count())
        sales.createOrReplaceTempView("sales")
        grouped = spark.sql(
            "SELECT region, COUNT(*) AS sale_count, "
            "SUM(amount_cents) AS total_amount_cents "
            "FROM sales GROUP BY region ORDER BY region"
        )
        rows = grouped.collect()
        regions = {
            str(row["region"]): {
                "sale_count": int(row["sale_count"]),
                "total_amount_cents": int(row["total_amount_cents"]),
            }
            for row in rows
        }
        output_path = f"{args.output_dir.rstrip('/')}/region_sales"
        grouped.write.mode("overwrite").parquet(output_path)
        total_amount_cents = sum(
            int(item["total_amount_cents"]) for item in regions.values()
        )
        metrics = {
            "schema": "dataops.kubernetes-spark.kind-metrics.v1",
            "mode": args.mode,
            "spark_action": "read_csv_group_by_region_write_parquet",
            "spark_version": str(spark.version),
            "input_rows": input_rows,
            "region_count": len(regions),
            "regions": regions,
            "total_amount_cents": total_amount_cents,
            "parquet_path": output_path,
        }
        metrics_path = Path(os.environ["REMOTE_SPARK_METRICS_PATH"])
        _write_metrics(metrics_path, metrics)
        print(
            f"KIND_SPARK_ACTION_DONE mode={args.mode} rows={input_rows} "
            f"regions={len(regions)} total_amount_cents={total_amount_cents}",
            flush=True,
        )
        print(
            f"KIND_SPARK_PARQUET_WRITTEN path={output_path}",
            flush=True,
        )
        print(
            f"KIND_SPARK_METRICS_READY path={metrics_path} "
            f"bytes={metrics_path.stat().st_size}",
            flush=True,
        )
    finally:
        spark.stop()

    if args.mode in ("cancel", "timeout"):
        print(f"KIND_SPARK_HOLDING mode={args.mode}", flush=True)
        time.sleep(max(0.0, args.hold_seconds))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
