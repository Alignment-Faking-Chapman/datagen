import os
import io
import math
import shutil
import logging
import pandas as pd

logger = logging.getLogger(__name__)

def estimate_rows_per_chunk(df: pd.DataFrame, max_chunk_size_mb: float) -> int:
    """
    Estimates the number of rows that can fit into a single Parquet file under the limit.
    Uses the first 100 rows to estimate the average compressed size per row.
    """
    num_rows = len(df)
    test_rows = min(num_rows, 100)
    if test_rows == 0:
        return 1000

    test_df = df.iloc[:test_rows]
    buffer = io.BytesIO()
    try:
        test_df.to_parquet(buffer, index=False)
        compressed_size = len(buffer.getvalue())
    except Exception as e:
        logger.warning(f"Failed to estimate Parquet size in memory: {e}. Falling back to default row estimation.")
        # Fallback estimation based on memory usage
        compressed_size = test_df.memory_usage(deep=True).sum() * 0.3 # assume 30% compression

    avg_row_size_bytes = compressed_size / test_rows
    target_size_bytes = max_chunk_size_mb * 1024 * 1024
    
    # Use a safety factor of 0.85 to handle text length variability
    safety_factor = 0.85
    estimated_rows = int((target_size_bytes * safety_factor) / avg_row_size_bytes)
    
    # Ensure at least 1 row per chunk
    return max(1, estimated_rows)

def write_parquet_chunks(df: pd.DataFrame, output_dir: str, max_chunk_size_mb: float) -> list[str]:
    """
    Splits the dataframe and writes to parquet chunks of size <= max_chunk_size_mb.
    Includes a safety checker that recursively splits a chunk if its final disk size exceeds the limit.
    """
    if os.path.exists(output_dir):
        # Clear existing directory to avoid stale files
        shutil.rmtree(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    if df.empty:
        logger.warning("Empty DataFrame provided. Writing empty parquet file.")
        empty_path = os.path.join(output_dir, "data-00000-of-00001.parquet")
        df.to_parquet(empty_path, index=False)
        return [empty_path]

    rows_per_chunk = estimate_rows_per_chunk(df, max_chunk_size_mb)
    logger.info(f"Estimated rows per chunk: {rows_per_chunk} (for target size {max_chunk_size_mb} MB)")

    # Initial slice mapping
    initial_chunks = []
    num_rows = len(df)
    num_initial_chunks = math.ceil(num_rows / rows_per_chunk)
    
    for i in range(num_initial_chunks):
        start_idx = i * rows_per_chunk
        end_idx = min(start_idx + rows_per_chunk, num_rows)
        initial_chunks.append(df.iloc[start_idx:end_idx])

    # Queue of dataframes to write.
    # Each item is a tuple: (dataframe, chunk_id)
    write_queue = [(chunk_df, i) for i, chunk_df in enumerate(initial_chunks)]
    written_files = []
    
    max_chunk_bytes = max_chunk_size_mb * 1024 * 1024
    
    while write_queue:
        current_df, chunk_id = write_queue.pop(0)
        
        # Temp file name to check size
        temp_name = f"data-chunk-{chunk_id}.parquet"
        temp_path = os.path.join(output_dir, temp_name)
        
        current_df.to_parquet(temp_path, index=False)
        file_size = os.path.getsize(temp_path)
        
        if file_size > max_chunk_bytes and len(current_df) > 1:
            # The chunk exceeded the max size! Split it in half.
            os.remove(temp_path)
            mid = len(current_df) // 2
            logger.warning(
                f"Chunk {chunk_id} with {len(current_df)} rows size on disk ({file_size / (1024*1024):.2f} MB) "
                f"exceeded maximum size limit {max_chunk_size_mb} MB. Splitting in half."
            )
            write_queue.insert(0, (current_df.iloc[mid:], f"{chunk_id}b"))
            write_queue.insert(0, (current_df.iloc[:mid], f"{chunk_id}a"))
        else:
            written_files.append((temp_path, current_df))

    # Rename files to follow standard dataset format: data-00000-of-0000N.parquet
    total_chunks = len(written_files)
    final_paths = []
    
    for i, (temp_path, chunk_df) in enumerate(written_files):
        filename = f"data-{i:05d}-of-{total_chunks:05d}.parquet"
        final_path = os.path.join(output_dir, filename)
        os.rename(temp_path, final_path)
        
        actual_size_mb = os.path.getsize(final_path) / (1024 * 1024)
        logger.info(f"Wrote chunk {i+1}/{total_chunks}: {filename} (size: {actual_size_mb:.2f} MB, rows: {len(chunk_df)})")
        final_paths.append(final_path)

    return final_paths

def chunk_jsonl_to_parquet(jsonl_path: str, output_dir: str, max_chunk_size_mb: float) -> list[str]:
    """
    Utility function that loads a JSONL file, parses it to a DataFrame,
    and runs the parquet chunking logic.
    """
    logger.info(f"Reading JSONL file from {jsonl_path}...")
    try:
        df = pd.read_json(jsonl_path, lines=True)
    except Exception as e:
        logger.error(f"Failed to read JSONL file: {e}")
        raise ValueError(f"Could not load JSONL file at {jsonl_path}: {e}")
        
    return write_parquet_chunks(df, output_dir, max_chunk_size_mb)
