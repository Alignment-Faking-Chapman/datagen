import os
import json
import logging
import asyncio
import pandas as pd
from typing import List, Dict, Any, Optional
import tqdm.asyncio

from chapman_datagen.config import PipelineConfig, StepConfig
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
        # Load from Hugging Face Hub using the `datasets` library
        try:
            from datasets import load_dataset
        except ImportError:
            raise ImportError(
                "The 'datasets' library is required to load Hugging Face datasets. "
                "Please install it using: pip install datasets"
            )
        
        logger.info(f"Loading Hugging Face dataset '{input_cfg.repo_id}' (split: '{input_cfg.split or 'train'}', subset: '{input_cfg.subset or 'default'}')...")
        try:
            ds = load_dataset(
                input_cfg.repo_id,
                name=input_cfg.subset,
                split=input_cfg.split or "train"
            )
            records = ds.to_list()
        except Exception as e:
            raise ValueError(f"Failed to load dataset '{input_cfg.repo_id}' from Hugging Face: {e}")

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

    # Apply general sample limit if specified
    if input_cfg.limit and input_cfg.limit > 0:
        logger.info(f"Limiting loaded records to the first {input_cfg.limit} samples.")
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
    global_temp: float,
    global_max_tokens: int,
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
    steps: List[StepConfig],
    generator: Generator,
    config: PipelineConfig,
    semaphore: asyncio.Semaphore,
    output_file: Any,
    write_lock: asyncio.Lock
) -> Dict[str, Any]:
    """
    Passes a record through all pipeline steps sequentially,
    then writes the result incrementally to the JSONL output file.
    """
    current_record = record.copy()
    
    for step in steps:
        current_record = await execute_step_for_record(
            record=current_record,
            step=step,
            generator=generator,
            global_model=config.api.model,
            global_temp=config.api.temperature,
            global_max_tokens=config.api.max_tokens,
            global_enable_thinking=config.api.enable_thinking,
            semaphore=semaphore
        )
    
    # Save incrementally to JSONL file under the lock
    async with write_lock:
        output_file.write(json.dumps(current_record) + "\n")
        output_file.flush()
        
    return current_record


async def run_generation_pipeline_async(config: PipelineConfig) -> List[Dict[str, Any]]:
    """
    Executes the generation phase asynchronously.
    """
    # 1. Initialize generator client
    generator = Generator(
        api_key=config.api.api_key,
        base_url=config.api.base_url,
        api_type=config.api.api_type
    )

    # 2. Load inputs
    records = load_inputs(config, generator)
    if not records:
        logger.warning("No input records found to process.")
        return []

    logger.info(f"Loaded {len(records)} records. Starting execution steps...")

    # Ensure output file directory exists
    jsonl_path = config.output.jsonl_path
    os.makedirs(os.path.dirname(os.path.abspath(jsonl_path)) or ".", exist_ok=True)

    # 3. Process records in parallel with concurrency semaphore
    semaphore = asyncio.Semaphore(config.api.concurrency_limit)
    write_lock = asyncio.Lock()
    
    # Open the file in write mode to clear previous runs
    processed_records = []
    with open(jsonl_path, "w", encoding="utf-8") as f:
        tasks = [
            process_record_pipeline(
                record=record,
                steps=config.steps,
                generator=generator,
                config=config,
                semaphore=semaphore,
                output_file=f,
                write_lock=write_lock
            )
            for record in records
        ]

        logger.info(f"Running pipeline with concurrency limit={config.api.concurrency_limit}...")
        # Use tqdm to show async progress bar
        for task in tqdm.asyncio.tqdm.as_completed(tasks, total=len(records), desc="Generating dataset"):
            res = await task
            processed_records.append(res)
            
    logger.info(f"Generation phase complete. Wrote {len(processed_records)} records to {jsonl_path}")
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
        logger.info(f"Pipeline execution complete. Dataset uploaded to: {repo_url}")
    else:
        logger.info("No Hugging Face repository configured. Skipping upload phase.")
        logger.info("Pipeline execution complete.")

    return results
