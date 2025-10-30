"""
Spark utilities: opt-in Spark usage controlled by environment variables.
- Set UPI_USE_SPARK=true to enable Spark in ETL.
- Optionally set UPI_SPARK_MASTER (default local[*]).
"""
from __future__ import annotations

import os
from typing import Optional


def is_spark_enabled() -> bool:
    return os.getenv("UPI_USE_SPARK", "false").lower() == "true"


def get_spark_session(app_name: str = "BigUPI-AuditLens-ETL", master: Optional[str] = None):
    from pyspark.sql import SparkSession

    master = master or os.getenv("UPI_SPARK_MASTER", "local[*]")

    builder = (
        SparkSession.builder.appName(app_name)
        .master(master)
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.shuffle.partitions", os.getenv("UPI_SPARK_SHUFFLE_PARTITIONS", "200"))
    )

    # Allow overriding warehouse dir if needed
    warehouse_dir = os.getenv("UPI_SPARK_WAREHOUSE_DIR")
    if warehouse_dir:
        builder = builder.config("spark.sql.warehouse.dir", warehouse_dir)

    spark = builder.getOrCreate()
    return spark
