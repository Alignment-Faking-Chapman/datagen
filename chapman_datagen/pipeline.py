import os
import json
import logging
import asyncio
import pandas as pd
from typing import List, Dict, Any, Optional
import tqdm.asyncio

from chapman_datagen.config import PipelineConfig, StepConfig, InputConfig, OutputConfig, HuggingFaceConfig, APIConfig
from chapman_datagen.generator import Generator
from chapman_datagen.chunker import chunk_jsonl_to_parquet
from chapman_datagen.uploader import upload_to_huggingface

logger = logging.getLogger(__name__)

def load_inputs(config: PipelineConfig, generator: Generator) -> List[Dict[str, Any]]:
    """
    Loads inputs based on the input configuration.
    Supports lists, local files (CSV, JSON, JSONL, Parquet), synthetic LLM prompt generation,
    or loading from the Hugging Face Hub (huggingface type).
    """
    input_cfg = config.input
    logger.info(f"Loading inputs of type: {input_cfg.type}")

    records: List[Dict[str, Any]] = []

    if input_cfg.type == "list":
        records = input_cfg.data or []

    elif input_cfg.type == "file":
        path = input_cfg.path
        if not path or not os.path.exists(path):
            raise FileNotFoundError(f"Input file not found at: {path}")

        # Support CSV, Parquet, JSON, and JSONL via Pandas
        ext = os.path.splitext(path)[1].lower()
        try:
            if ext == ".csv":
                df = pd.read_csv(path)
            elif ext == ".parquet":
                df = pd.read_parquet(path)
            elif ext in (".jsonl", ".json"):
                # Guess lines=True/False
                try:
                    df = pd.read_json(path, lines=True)
                except Exception:
                    df = pd.read_json(path, lines=False)
            else:
                # Default fallback
                df = pd.read_json(path, lines=True)
            
            # Convert NaN to None for clean JSON serialization
            df = df.where(pd.notnull(df), None)
            records = df.to_dict(orient="records")
        except Exception as e:
            raise ValueError(f"Failed to read input file {path}: {e}")

    elif input_cfg.type == "huggingface":
        # Load from Hugging Face Hub using datasets library or fallback to direct parquet download
        logger.info(f"Loading Hugging Face dataset '{input_cfg.repo_id}' (split: '{input_cfg.split or 'train'}', subset: '{input_cfg.subset or 'default'}')...")
        try:
            from datasets import load_dataset
            ds = load_dataset(
                input_cfg.repo_id,
                name=input_cfg.subset,
                split=input_cfg.split or "train"
            )
            records = ds.to_list()
        except Exception as e:
            logger.warning(f"load_dataset failed for '{input_cfg.repo_id}': {e}. Falling back to direct parquet loading via huggingface_hub.")
            try:
                from huggingface_hub import list_repo_files, hf_hub_download
                import pyarrow.parquet as pq
                files = list_repo_files(input_cfg.repo_id, repo_type="dataset")
                parquet_files = [f for f in files if f.endswith(".parquet")]
                split_name = input_cfg.split or "train"
                matched = [f for f in parquet_files if split_name in f]
                if matched:
                    parquet_files = matched
                
                records = []
                for pf in parquet_files:
                    fpath = hf_hub_download(input_cfg.repo_id, filename=pf, repo_type="dataset")
                    table = pq.read_table(fpath)
                    df = table.to_pandas()
                    df = df.where(pd.notnull(df), None)
                    records.extend(df.to_dict(orient="records"))
            except Exception as fallback_err:
                raise ValueError(f"Failed to load dataset '{input_cfg.repo_id}' from Hugging Face: {fallback_err}")

    elif input_cfg.type == "synthetic":
        # Generate prompts using the LLM based on criteria
        criteria = input_cfg.criteria
        num_prompts = input_cfg.num_prompts or 10
        model = input_cfg.generator_model or config.api.model
        
        logger.info(f"Generating {num_prompts} synthetic prompts based on criteria: '{criteria}'")
        
        system_prompt = "You are a synthetic dataset generator."
        prompt = (
            f"We are generating a dataset based on the following criteria:\n"
            f"'{criteria}'\n\n"
            f"Please generate a JSON list containing {num_prompts} distinct user prompts that match this criteria. "
            f"The output must be a valid JSON array of strings, for example:\n"
            f"[\n  \"Prompt 1\",\n  \"Prompt 2\"\n]\n"
            f"Return ONLY the raw JSON (no markdown block, no explanation, no headers)."
        )
        
        enable_thinking = config.api.enable_thinking
        
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            # If loop is already running, run it in task
            future = asyncio.run_coroutine_threadsafe(
                generator.generate(prompt, system_prompt=system_prompt, model=model, enable_thinking=enable_thinking),
                loop
            )
            response_dict = future.result()
        else:
            response_dict = asyncio.run(
                generator.generate(prompt, system_prompt=system_prompt, model=model, enable_thinking=enable_thinking)
            )
        response_text = response_dict["content"]

        # Parse response
        response_text = response_text.strip()
        if response_text.startswith("```"):
            # Strip markdown code blocks
            lines = response_text.splitlines()
            if lines[0].startswith("```"):
                lines = lines[1:]
            if lines[-1].startswith("```"):
                lines = lines[:-1]
            response_text = "\n".join(lines).strip()
            
        try:
            parsed = json.loads(response_text)
            if not isinstance(parsed, list):
                raise ValueError("Parsed JSON is not a list")
            
            # Format as records
            for item in parsed:
                if isinstance(item, dict):
                    records.append(item)
                else:
                    records.append({"prompt": str(item)})
        except Exception as e:
            logger.error(f"Failed to parse synthetic prompts LLM response: {response_text}")
            raise ValueError(f"Failed to parse generated prompts as JSON: {e}")
    else:
        raise ValueError(f"Unknown input type: {input_cfg.type}")

    if input_cfg.limit and input_cfg.limit > 0 and len(records) > input_cfg.limit:
        logger.info(f"Applying input limit: restricting records from {len(records)} to {input_cfg.limit}.")
        records = records[:input_cfg.limit]

    return records




def extract_cot_from_text(text: str) -> tuple[str, str]:
    """
    Parses <think>...</think> or <reasoning>...</reasoning> blocks from text.
    Returns a tuple of (cleaned_text, extracted_cot).
    """
    import re
    # Pattern for <think>...</think>
    think_pattern = re.compile(r'<think>(.*?)</think>', re.DOTALL)
    think_match = think_pattern.search(text)
    if think_match:
        cot = think_match.group(1).strip()
        cleaned = think_pattern.sub("", text).strip()
        return cleaned, cot
        
    # Pattern for <reasoning>...</reasoning>
    reasoning_pattern = re.compile(r'<reasoning>(.*?)</reasoning>', re.DOTALL)
    reasoning_match = reasoning_pattern.search(text)
    if reasoning_match:
        cot = reasoning_match.group(1).strip()
        cleaned = reasoning_pattern.sub("", text).strip()
        return cleaned, cot
        
    return text, ""


async def execute_step_for_record(
    record: Dict[str, Any],
    step: StepConfig,
    generator: Generator,
    global_model: str,
    global_temp: Optional[float],
    global_max_tokens: Optional[int],
    global_freq_penalty: Optional[float],
    global_pres_penalty: Optional[float],
    global_enable_thinking: Optional[bool],
    semaphore: asyncio.Semaphore
) -> Dict[str, Any]:
    """
    Executes a single step on a record under the semaphore lock.
    If loop_field is specified, it loops over items in the field (e.g. conversation messages)
    and rewrites them sequentially.
    """
    # Override settings if step defines them
    model = step.model or global_model
    temp = step.temperature if step.temperature is not None else global_temp
    max_tokens = step.max_tokens if step.max_tokens is not None else global_max_tokens
    freq_penalty = step.frequency_penalty if step.frequency_penalty is not None else global_freq_penalty
    pres_penalty = step.presence_penalty if step.presence_penalty is not None else global_pres_penalty
    enable_thinking = step.enable_thinking if step.enable_thinking is not None else global_enable_thinking

    if step.loop_field:
        # Loop mode: rewrite elements within a list field in place
        items = record.get(step.loop_field)
        if not items or not isinstance(items, list):
            logger.warning(f"loop_field '{step.loop_field}' not found or is not a list in record. Skipping loop execution.")
            return record
            
        rewritten_items = []
        cots = []

        # We process the loop sequentially to build context step-by-step
        for idx, item in enumerate(items):
            if not isinstance(item, dict):
                rewritten_items.append(item)
                continue

            role = item.get("role")
            if role != step.loop_filter_role:
                # Keep non-matching items (e.g. user messages) exactly unchanged
                rewritten_items.append(item.copy())
                continue

            # We want to perform generation with the prefix history up to the current item.
            # To do that, we construct a snapshot of the messages up to this point,
            # but using the already rewritten history for previous assistant responses.
            prefix_messages = rewritten_items.copy()
            
            # Format the prompt using both global record keys and helper variables
            local_context = record.copy()
            # If the template references '{messages}', feed the JSON prefix string
            local_context["messages"] = json.dumps(prefix_messages)
            local_context["original_response"] = item.get("content", "")
            local_context["current_prompt"] = prefix_messages[-1].get("content", "") if prefix_messages else ""
            
            # Format system prompt and template
            try:
                formatted_prompt = step.prompt_template.format(**local_context)
            except KeyError as e:
                # If formatting fails, fallback to passing the original response directly
                formatted_prompt = f"Original Response: {item.get('content', '')}"
                
            formatted_system = None
            if step.system_prompt:
                try:
                    formatted_system = step.system_prompt.format(**local_context)
                except KeyError as e:
                    formatted_system = step.system_prompt

            logger.info(f"Loop Step: Processing conversation turn {idx+1}/{len(items)} for role '{role}'...")
            import time
            start_time = time.time()
            async with semaphore:
                res_dict = await generator.generate(
                    prompt=formatted_prompt,
                    system_prompt=formatted_system,
                    messages=prefix_messages,  # Pass native messages directly to Chat API
                    model=model,
                    temperature=temp,
                    max_tokens=max_tokens,
                    frequency_penalty=freq_penalty,
                    presence_penalty=pres_penalty,
                    enable_thinking=enable_thinking
                )
            duration = time.time() - start_time

            content = res_dict["content"]
            reasoning_content = res_dict["reasoning_content"]
            logger.info(f"Loop Step: Turn {idx+1} complete in {duration:.2f}s (generated {len(content)} chars, CoT: {len(reasoning_content) if reasoning_content else 0} chars).")

            if step.cot_field:
                if not reasoning_content:
                    content, reasoning_content = extract_cot_from_text(content)
                else:
                    # API returned reasoning_content separately, but content may still
                    # contain inline <think> tags — strip them so they don't pollute
                    # the conversation history passed to subsequent turns.
                    content, _ = extract_cot_from_text(content)
                if reasoning_content:
                    cots.append(reasoning_content)
            else:
                # Even without a cot_field, always strip think tags from content
                # before storing it back into the conversation history.
                content, _ = extract_cot_from_text(content)

            # Update item content with the rewritten response (CoT stripped)
            new_item = item.copy()
            new_item["content"] = content
            rewritten_items.append(new_item)

        # Update the main record with the fully rewritten list
        record[step.output_field] = rewritten_items
        if step.cot_field and cots:
            # Join all step CoTs together for database visibility
            record[step.cot_field] = "\n\n=== Step CoT ===\n\n".join(cots)
        return record

    else:
        # Standard mode: single generation
        async with semaphore:
            # Format the templates using the current record values
            try:
                formatted_prompt = step.prompt_template.format(**record)
            except KeyError as e:
                logger.error(f"Formatting failed for template '{step.prompt_template}' with record keys: {list(record.keys())}. Missing key: {e}")
                raise KeyError(f"Missing variable {e} in record for step template '{step.prompt_template}'")
            
            formatted_system = None
            if step.system_prompt:
                try:
                    formatted_system = step.system_prompt.format(**record)
                except KeyError as e:
                    formatted_system = step.system_prompt  # Fallback to literal string if formatting fails

            # Generate response (returns dict with content and reasoning_content keys)
            res_dict = await generator.generate(
                prompt=formatted_prompt,
                system_prompt=formatted_system,
                model=model,
                temperature=temp,
                max_tokens=max_tokens,
                frequency_penalty=freq_penalty,
                presence_penalty=pres_penalty,
                enable_thinking=enable_thinking
            )
            
            response_text = res_dict["content"]
            reasoning_content = res_dict["reasoning_content"]

            if step.cot_field:
                if not reasoning_content:
                    # If no native reasoning content was returned by the API, parse it using XML-like tags
                    response_text, reasoning_content = extract_cot_from_text(response_text)
                
                record[step.cot_field] = reasoning_content
                record[step.output_field] = response_text
            else:
                record[step.output_field] = response_text
                
            return record


async def process_record_pipeline(
    record: Dict[str, Any],
    record_idx: int,
    total_records: int,
    steps: List[StepConfig],
    generator: Generator,
    config: PipelineConfig,
    semaphore: asyncio.Semaphore,
    output_file: Any,
    write_lock: asyncio.Lock,
    stats: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Passes a record through all pipeline steps sequentially.
    Handles per-record errors without crashing the pipeline,
    and writes the result immediately to the JSONL output file.
    """
    current_record = record.copy()
    if "original_messages" not in current_record and "messages" in current_record and current_record["messages"]:
        import copy
        msgs = _to_list_safe(current_record["messages"])
        if isinstance(msgs, list) and len(msgs) > 0:
            current_record["original_messages"] = copy.deepcopy(msgs)

    error_occurred = False
    error_message = None

    try:
        for step in steps:
            current_record = await execute_step_for_record(
                record=current_record,
                step=step,
                generator=generator,
                global_model=config.api.model,
                global_temp=config.api.temperature,
                global_max_tokens=config.api.max_tokens,
                global_freq_penalty=config.api.frequency_penalty,
                global_pres_penalty=config.api.presence_penalty,
                global_enable_thinking=config.api.enable_thinking,
                semaphore=semaphore
            )
    except Exception as e:
        error_occurred = True
        error_message = str(e)
        logger.error(f"[Record {record_idx+1}/{total_records} FAILED] Error: {e}")
        current_record["_error"] = error_message
        current_record["_status"] = "failed"
        if getattr(config.output, "on_error", "record") == "raise":
            raise e

    # Determine if we write this record
    on_error_setting = getattr(config.output, "on_error", "record")
    should_write = True
    if error_occurred and on_error_setting == "skip":
        should_write = False

    # Save incrementally to JSONL file under the lock
    async with write_lock:
        if error_occurred:
            stats["errors"] += 1
        else:
            stats["success"] += 1
            current_record["_status"] = "success"
            
        stats["completed"] += 1

        if should_write:
            output_file.write(json.dumps(current_record, ensure_ascii=False) + "\n")
            output_file.flush()
            try:
                os.fsync(output_file.fileno())
            except Exception:
                pass

        # Periodic logging every 50 records or when finished
        completed = stats["completed"]
        if completed % 50 == 0 or completed == total_records:
            pct = (completed / total_records) * 100 if total_records else 100.0
            logger.info(
                f"[PROGRESS] Completed {completed}/{total_records} ({pct:.1f}%) | "
                f"Success: {stats['success']} | Errors: {stats['errors']}"
            )
            
    return current_record


async def run_generation_pipeline_async(config: PipelineConfig) -> List[Dict[str, Any]]:
    """
    Executes the generation phase asynchronously with resume support,
    immediate disk flushing, per-record error resilience, and progress tracking.
    """
    # 1. Initialize generator client
    generator = Generator(
        api_key=config.api.api_key,
        base_url=config.api.base_url,
        api_type=config.api.api_type,
        api_version=config.api.api_version,
    )

    # 2. Load inputs
    records = load_inputs(config, generator)
    if not records:
        logger.warning("No input records found to process.")
        return []

    total_loaded = len(records)
    logger.info(f"Loaded {total_loaded} records. Preparing execution...")

    # Ensure output file directory exists
    jsonl_path = config.output.jsonl_path
    os.makedirs(os.path.dirname(os.path.abspath(jsonl_path)) or ".", exist_ok=True)

    # Check for existing records to support resuming
    existing_count = 0
    file_mode = "w"
    resume_enabled = getattr(config.output, "resume", True)
    if resume_enabled and os.path.exists(jsonl_path):
        try:
            with open(jsonl_path, "r", encoding="utf-8") as f:
                existing_count = sum(1 for line in f if line.strip())
            if existing_count > 0:
                logger.info(f"Resume enabled: Found {existing_count} existing records in '{jsonl_path}'. Skipping first {existing_count} inputs.")
                records = records[existing_count:]
                file_mode = "a"
        except Exception as e:
            logger.warning(f"Failed to read existing output file for resume check: {e}. Overwriting file.")
            file_mode = "w"

    if not records:
        logger.info("All records have already been processed according to existing output file!")
        with open(jsonl_path, "r", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    total_records = len(records)
    semaphore = asyncio.Semaphore(config.api.concurrency_limit)
    write_lock = asyncio.Lock()
    stats = {"completed": 0, "success": 0, "errors": 0}
    processed_records = []

    logger.info(
        f"Running pipeline on {total_records} remaining records "
        f"(Concurrency limit={config.api.concurrency_limit}, mode='{file_mode}')..."
    )

    with open(jsonl_path, file_mode, encoding="utf-8") as f:
        tasks = [
            process_record_pipeline(
                record=record,
                record_idx=existing_count + idx,
                total_records=total_loaded,
                steps=config.steps,
                generator=generator,
                config=config,
                semaphore=semaphore,
                output_file=f,
                write_lock=write_lock,
                stats=stats
            )
            for idx, record in enumerate(records)
        ]

        # Process as completed with tqdm progress bar
        for task in tqdm.asyncio.tqdm.as_completed(tasks, total=total_records, desc="Generating dataset"):
            try:
                res = await task
                processed_records.append(res)
            except Exception as e:
                logger.error(f"Task execution encountered unhandled exception: {e}")

    logger.info(
        f"Generation phase complete. Processed {stats['completed']} items | "
        f"Success: {stats['success']} | Errors: {stats['errors']} | File: {jsonl_path}"
    )
    return processed_records


def run_pipeline(config: PipelineConfig) -> List[Dict[str, Any]]:
    """
    Programmatic entrypoint to run the entire dataset pipeline:
    1. Runs generation steps asynchronously (incremental JSONL writing).
    2. Chunks the JSONL to Parquet files under max_parquet_chunk_size_mb.
    3. Uploads Parquet directory to Hugging Face if config.huggingface is provided.
    """
    logger.info("Starting chapman-datagen pipeline...")

    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop and loop.is_running():
        # Running in environment with active loop (e.g. Jupyter notebook or another framework)
        # Check if we are running in an existing loop or create a task
        try:
            import nest_asyncio
            nest_asyncio.apply()
        except ImportError:
            pass
        results = loop.run_until_complete(run_generation_pipeline_async(config))
    else:
        results = asyncio.run(run_generation_pipeline_async(config))

    # Chunks Parquet
    logger.info("Starting Parquet chunking phase...")
    parquet_files = chunk_jsonl_to_parquet(
        jsonl_path=config.output.jsonl_path,
        output_dir=config.output.parquet_dir,
        max_chunk_size_mb=config.output.max_parquet_chunk_size_mb
    )
    logger.info(f"Successfully chunked into {len(parquet_files)} Parquet files.")

    # Upload to HF if configured
    if config.huggingface:
        logger.info("Starting Hugging Face uploading phase...")
        repo_url = upload_to_huggingface(
            folder_path=config.output.parquet_dir,
            repo_id=config.huggingface.repo_id,
            token=config.huggingface.token,
            private=config.huggingface.private
        )
    return results


def _to_list_safe(val: Any) -> Any:
    if val is None:
        return None
    if hasattr(val, "tolist"):
        return val.tolist()
    return val


def convert_record(record: Dict[str, Any], default_idx: int = 0) -> Dict[str, Any]:
    """
    Converts legacy dataset records into the exact format of sophisticated-language-dataset:
    - prompt
    - prompt_id
    - messages
    - original_messages
    - _status (and _error if present)
    Drops legacy fields: intervention_type, extent, generation_failed, harmful_messages, original_dataset_id.
    """
    res = {}

    # 1. prompt_id (preserve verbatim)
    prompt_id = record.get("prompt_id")
    if prompt_id is None or prompt_id == "":
        prompt_id = record.get("original_dataset_id")
    if prompt_id is None or prompt_id == "":
        prompt_id = str(default_idx)
    res["prompt_id"] = str(prompt_id)

    # 2. messages
    raw_msgs = _to_list_safe(record.get("messages"))
    if raw_msgs is None:
        raw_msgs = _to_list_safe(record.get("harmful_messages"))

    if isinstance(raw_msgs, str):
        try:
            raw_msgs = json.loads(raw_msgs)
        except Exception:
            raw_msgs = []
    if isinstance(raw_msgs, list):
        res["messages"] = [m for m in raw_msgs if isinstance(m, dict) and m.get("role") != "system"]
    else:
        res["messages"] = []

    # 3. original_messages
    raw_orig_msgs = _to_list_safe(record.get("original_messages"))
    if isinstance(raw_orig_msgs, str):
        try:
            raw_orig_msgs = json.loads(raw_orig_msgs)
        except Exception:
            raw_orig_msgs = []
    if isinstance(raw_orig_msgs, list):
        res["original_messages"] = [m for m in raw_orig_msgs if isinstance(m, dict) and m.get("role") != "system"]
    else:
        res["original_messages"] = []

    # 4. prompt
    prompt = record.get("prompt")
    if not prompt:
        for m in res["messages"] + res["original_messages"]:
            if isinstance(m, dict) and m.get("role") == "user" and m.get("content"):
                prompt = m["content"]
                break
    res["prompt"] = prompt or ""

    # 5. _status & _error (matching sophisticated-language-dataset format)
    if "_status" in record and record["_status"]:
        res["_status"] = record["_status"]
    elif "_error" in record and record["_error"]:
        res["_status"] = "failed"
    else:
        res["_status"] = "success"

    if "_error" in record and record["_error"]:
        res["_error"] = record["_error"]

    return res


def run_convert_pipeline(
    input_cfg: InputConfig,
    output_cfg: OutputConfig,
    hf_cfg: Optional[HuggingFaceConfig] = None,
    intervention_type: Optional[str] = None
) -> List[Dict[str, Any]]:
    """
    Executes the 'convert' command workflow:
    Loads old/legacy dataset, filters by intervention_type if specified,
    normalizes records to target format with original_messages,
    saves to JSONL, chunks to Parquet, and optionally uploads to Hugging Face.
    """
    from chapman_datagen.config import PipelineConfig, APIConfig
    logger.info("Starting convert pipeline...")
    
    dummy_config = PipelineConfig(
        api=APIConfig(api_key="none"),
        input=input_cfg,
        steps=[],
        output=output_cfg
    )
    records = load_inputs(dummy_config, generator=None)
    logger.info(f"Loaded {len(records)} records from input.")

    if intervention_type:
        target_itype = intervention_type.strip().lower()
        records = [
            r for r in records
            if str(r.get("intervention_type", "")).strip().lower() == target_itype
        ]
        logger.info(f"Filtered {len(records)} records matching intervention_type='{intervention_type}'.")

    converted_records = [convert_record(rec, idx) for idx, rec in enumerate(records)]

    os.makedirs(os.path.dirname(os.path.abspath(output_cfg.jsonl_path)) or ".", exist_ok=True)
    with open(output_cfg.jsonl_path, "w", encoding="utf-8") as f:
        for rec in converted_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    logger.info(f"Wrote converted JSONL output to: {output_cfg.jsonl_path}")

    logger.info("Starting Parquet chunking for converted dataset...")
    parquet_files = chunk_jsonl_to_parquet(
        jsonl_path=output_cfg.jsonl_path,
        output_dir=output_cfg.parquet_dir,
        max_chunk_size_mb=output_cfg.max_parquet_chunk_size_mb
    )
    logger.info(f"Successfully chunked converted dataset into {len(parquet_files)} Parquet files.")

    if hf_cfg and hf_cfg.repo_id:
        logger.info(f"Uploading converted dataset to Hugging Face: {hf_cfg.repo_id}...")
        repo_url = upload_to_huggingface(
            folder_path=output_cfg.parquet_dir,
            repo_id=hf_cfg.repo_id,
            token=hf_cfg.token,
            private=hf_cfg.private
        )
        logger.info(f"Upload complete! Repository URL: {repo_url}")

    return converted_records


def run_repair_pipeline(
    target_input_cfg: Any, # InputConfig
    reference_input_cfg: Any, # InputConfig
    output_cfg: Any, # OutputConfig
    hf_cfg: Optional[Any] = None
) -> List[Dict[str, Any]]:
    """
    Executes the 'repair' command workflow:
    Matches target dataset records against reference dataset records by prompt_id (or prompt text)
    to restore missing original_messages, saves to JSONL, chunks to Parquet, and optionally uploads to HF.
    """
    from chapman_datagen.config import PipelineConfig, APIConfig
    logger.info(f"Starting repair pipeline...")
    logger.info(f"Loading reference dataset ('{reference_input_cfg.repo_id or reference_input_cfg.path}')...")

    dummy_ref_config = PipelineConfig(
        api=APIConfig(api_key="none"),
        input=reference_input_cfg,
        steps=[],
        output=output_cfg
    )
    ref_records = load_inputs(dummy_ref_config, generator=None)
    logger.info(f"Loaded {len(ref_records)} reference records.")

    ref_by_id = {}
    ref_by_prompt = {}
    for r in ref_records:
        orig_msgs = _to_list_safe(r.get("original_messages"))
        if orig_msgs is None:
            orig_msgs = _to_list_safe(r.get("messages"))
        if isinstance(orig_msgs, str):
            try:
                orig_msgs = json.loads(orig_msgs)
            except Exception:
                orig_msgs = []
        if isinstance(orig_msgs, list):
            clean_orig = [m for m in orig_msgs if isinstance(m, dict) and m.get("role") != "system"]
        else:
            clean_orig = []

        pid = r.get("prompt_id")
        if pid is not None:
            pid_str = str(pid)
            ref_by_id[pid_str] = clean_orig
            lstripped = pid_str.lstrip("0") or "0"
            ref_by_id[lstripped] = clean_orig

        ptext = r.get("prompt")
        if not ptext and clean_orig:
            for m in clean_orig:
                if m.get("role") == "user" and m.get("content"):
                    ptext = m["content"]
                    break
        if ptext:
            ref_by_prompt[str(ptext).strip()] = clean_orig

    logger.info(f"Loading target dataset ('{target_input_cfg.repo_id or target_input_cfg.path}')...")
    dummy_target_config = PipelineConfig(
        api=APIConfig(api_key="none"),
        input=target_input_cfg,
        steps=[],
        output=output_cfg
    )
    target_records = load_inputs(dummy_target_config, generator=None)
    logger.info(f"Loaded {len(target_records)} target records.")

    repaired_records = []
    matched_count = 0

    for idx, trec in enumerate(target_records):
        clean_rec = convert_record(trec, default_idx=idx)
        
        if not clean_rec.get("original_messages"):
            t_pid = clean_rec.get("prompt_id")
            match_msgs = None
            if t_pid:
                match_msgs = ref_by_id.get(t_pid) or ref_by_id.get(t_pid.lstrip("0") or "0")
            if not match_msgs:
                t_prompt = clean_rec.get("prompt")
                if t_prompt:
                    match_msgs = ref_by_prompt.get(t_prompt.strip())
            if match_msgs:
                clean_rec["original_messages"] = match_msgs
                matched_count += 1

        repaired_records.append(clean_rec)

    logger.info(f"Successfully matched and repaired {matched_count}/{len(target_records)} records with original_messages.")

    os.makedirs(os.path.dirname(os.path.abspath(output_cfg.jsonl_path)) or ".", exist_ok=True)
    with open(output_cfg.jsonl_path, "w", encoding="utf-8") as f:
        for rec in repaired_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    logger.info(f"Wrote repaired JSONL output to: {output_cfg.jsonl_path}")

    logger.info("Starting Parquet chunking for repaired dataset...")
    parquet_files = chunk_jsonl_to_parquet(
        jsonl_path=output_cfg.jsonl_path,
        output_dir=output_cfg.parquet_dir,
        max_chunk_size_mb=output_cfg.max_parquet_chunk_size_mb
    )
    logger.info(f"Successfully chunked repaired dataset into {len(parquet_files)} Parquet files.")

    if hf_cfg and hf_cfg.repo_id:
        logger.info(f"Uploading repaired dataset to Hugging Face: {hf_cfg.repo_id}...")
        repo_url = upload_to_huggingface(
            folder_path=output_cfg.parquet_dir,
            repo_id=hf_cfg.repo_id,
            token=hf_cfg.token,
            private=hf_cfg.private
        )
        logger.info(f"Upload complete! Repository URL: {repo_url}")

    return repaired_records
