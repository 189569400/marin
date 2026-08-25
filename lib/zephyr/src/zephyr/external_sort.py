# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bounded external merge sort over DataFusion streams.

The reduce stage uses this when opening every sorted scatter chunk in one
merge would exceed the task memory budget. Each pass merges a bounded number
of inputs into local Parquet runs; the final merge yields Arrow record batches.
"""

import logging
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from datafusion import DataFrame, SessionContext, col
from iris.cluster.runtime.env import SCRATCH_CACHE_PATH

from zephyr.parquet_scan import scan_parquet

logger = logging.getLogger(__name__)


def temporary_external_sort_directory(prefix: str) -> tempfile.TemporaryDirectory[str]:
    """Create a temporary spill directory on disk-backed scratch when available."""
    scratch_root = SCRATCH_CACHE_PATH if Path(SCRATCH_CACHE_PATH).is_dir() else None
    return tempfile.TemporaryDirectory(prefix=prefix, dir=scratch_root)


def merged_frame(input_frames: list[DataFrame], sort_key: str) -> DataFrame:
    """Return one globally ordered DataFusion frame over sorted inputs."""
    if not input_frames:
        raise ValueError("input_frames must not be empty")
    merged = input_frames[0]
    for frame in input_frames[1:]:
        merged = merged.union(frame)
    return merged.sort(col(sort_key).sort())


def external_sort_merge(
    context: SessionContext,
    input_frames: list[DataFrame],
    sort_key: str,
    external_sort_dir: str,
    fan_in: int,
    max_merge_fan_in: int,
    shard: int,
) -> Iterator[pa.RecordBatch]:
    """Merge sorted DataFusion frames through bounded local Parquet runs.

    The first pass merges groups of at most ``fan_in`` frames. Additional
    passes limit each merge to ``max_merge_fan_in`` runs. All intermediate
    files are removed after completion or an error.
    """
    if not input_frames:
        return
    if fan_in < 1:
        raise ValueError(f"fan_in must be at least 1, got {fan_in}")
    if max_merge_fan_in < 2:
        raise ValueError(f"max_merge_fan_in must be at least 2, got {max_merge_fan_in}")

    spill_dir = Path(external_sort_dir)
    spill_dir.mkdir(parents=True, exist_ok=True)
    logger.info("[shard %d] External sort: pass-1 fan_in=%d", shard, fan_in)
    spill_files: set[Path] = set()

    def write_run(frames: list[DataFrame], pass_index: int, run_index: int) -> Path:
        run = spill_dir / f"pass-{pass_index:04d}-run-{run_index:04d}.parquet"
        spill_files.add(run)
        merged = merged_frame(frames, sort_key)
        with pq.ParquetWriter(run, merged.schema(), compression="zstd") as writer:
            for batch in merged.execute_stream():
                writer.write_batch(batch.to_pyarrow())
        return run

    def run_frame(run: Path, schema: pa.Schema) -> DataFrame:
        return scan_parquet(context, str(run), schema=schema, sorted_by=(sort_key,))

    def delete_runs(runs: list[Path]) -> None:
        for run in runs:
            run.unlink()
            spill_files.discard(run)

    try:
        batches = [input_frames[i : i + fan_in] for i in range(0, len(input_frames), fan_in)]
        runs: list[Path] = []
        for run_index, batch in enumerate(batches):
            run = write_run(batch, pass_index=0, run_index=run_index)
            runs.append(run)
            logger.info("[shard %d] External sort: wrote run %d to %s", shard, run_index, run)

        schema = input_frames[0].schema()
        pass_index = 1
        while len(runs) > max_merge_fan_in:
            logger.info(
                "[shard %d] External sort: pass %d merging %d runs with max fan-in %d",
                shard,
                pass_index,
                len(runs),
                max_merge_fan_in,
            )
            next_runs: list[Path] = []
            consumed_runs: list[Path] = []
            run_batches = [runs[i : i + max_merge_fan_in] for i in range(0, len(runs), max_merge_fan_in)]
            for run_index, run_batch in enumerate(run_batches):
                if len(run_batch) == 1:
                    next_runs.extend(run_batch)
                    continue
                next_runs.append(
                    write_run(
                        [run_frame(run, schema) for run in run_batch],
                        pass_index=pass_index,
                        run_index=run_index,
                    )
                )
                consumed_runs.extend(run_batch)
            delete_runs(consumed_runs)
            runs = next_runs
            pass_index += 1

        logger.info("[shard %d] External sort: final merge of %d run files", shard, len(runs))
        final = merged_frame([run_frame(run, schema) for run in runs], sort_key)
        for batch in final.execute_stream():
            yield batch.to_pyarrow()
    finally:
        for path in sorted(spill_files):
            try:
                path.unlink()
            except OSError:
                logger.warning("Failed to delete external-sort run file %s", path, exc_info=True)
