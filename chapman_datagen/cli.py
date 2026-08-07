import os
import sys
import argparse
import logging
import asyncio

from chapman_datagen.config import PipelineConfig, InputConfig, OutputConfig, HuggingFaceConfig
from chapman_datagen.pipeline import run_pipeline, run_generation_pipeline_async, run_convert_pipeline, run_repair_pipeline
from chapman_datagen.chunker import chunk_jsonl_to_parquet
from chapman_datagen.uploader import upload_to_huggingface

def setup_logging(verbose: bool):
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    # Silence third-party logs a bit unless in debug mode
    if not verbose:
        logging.getLogger("openai").setLevel(logging.WARNING)
        logging.getLogger("httpx").setLevel(logging.WARNING)
        logging.getLogger("urllib3").setLevel(logging.WARNING)
        logging.getLogger("huggingface_hub").setLevel(logging.WARNING)

def handle_run(args):
    """
    Handles 'run' subcommand: executes input -> generate -> chunk -> upload.
    """
    if not os.path.exists(args.config):
        print(f"Error: Config file not found at '{args.config}'", file=sys.stderr)
        sys.exit(1)
        
    config = PipelineConfig.from_json_file(args.config)
    
    # Overrides
    if args.api_key:
        config.api.api_key = args.api_key
    if args.base_url:
        config.api.base_url = args.base_url
    if args.hf_token:
        if config.huggingface:
            config.huggingface.token = args.hf_token
        else:
            print("Warning: Hugging Face token provided but 'huggingface' section missing in config.json. Upload will be skipped.")
    if args.repo_id:
        if config.huggingface:
            config.huggingface.repo_id = args.repo_id
        else:
            print("Warning: Hugging Face repo_id provided but 'huggingface' section missing in config.json. Upload will be skipped.")
            
    run_pipeline(config)

def handle_generate(args):
    """
    Handles 'generate' subcommand: only executes inputs and steps to generate output JSONL.
    """
    if not os.path.exists(args.config):
        print(f"Error: Config file not found at '{args.config}'", file=sys.stderr)
        sys.exit(1)
        
    config = PipelineConfig.from_json_file(args.config)
    
    if args.api_key:
        config.api.api_key = args.api_key
    if args.base_url:
        config.api.base_url = args.base_url
        
    logging.info("Starting generation phase only...")
    asyncio.run(run_generation_pipeline_async(config))
    logging.info(f"Generation phase complete. Output saved to {config.output.jsonl_path}")

def handle_process(args):
    """
    Handles 'process' subcommand: converts JSONL to Parquet chunks.
    """
    jsonl_path = args.jsonl
    parquet_dir = args.parquet_dir
    max_chunk_size = args.max_chunk_size
    
    if not jsonl_path or not os.path.exists(jsonl_path):
        # Check if config is provided to fallback
        if args.config and os.path.exists(args.config):
            config = PipelineConfig.from_json_file(args.config)
            jsonl_path = jsonl_path or config.output.jsonl_path
            parquet_dir = parquet_dir or config.output.parquet_dir
            max_chunk_size = max_chunk_size or config.output.max_parquet_chunk_size_mb
            
    if not jsonl_path or not os.path.exists(jsonl_path):
        print("Error: Valid JSONL path must be provided via --jsonl or config.json", file=sys.stderr)
        sys.exit(1)
    if not parquet_dir:
        print("Error: Output Parquet directory must be provided via --parquet-dir or config.json", file=sys.stderr)
        sys.exit(1)
    if max_chunk_size is None or max_chunk_size <= 0:
        max_chunk_size = 20.0

    logging.info(f"Starting Parquet chunking phase for {jsonl_path}...")
    chunk_jsonl_to_parquet(
        jsonl_path=jsonl_path,
        output_dir=parquet_dir,
        max_chunk_size_mb=max_chunk_size
    )
    logging.info(f"Parquet chunking phase complete. Saved to: {parquet_dir}")

def handle_upload(args):
    """
    Handles 'upload' subcommand: uploads Parquet chunks directory to HF.
    """
    parquet_dir = args.parquet_dir
    repo_id = args.repo_id
    hf_token = args.hf_token
    
    if not parquet_dir or not os.path.exists(parquet_dir):
        # Fallback to config.json
        if args.config and os.path.exists(args.config):
            config = PipelineConfig.from_json_file(args.config)
            parquet_dir = parquet_dir or config.output.parquet_dir
            if config.huggingface:
                repo_id = repo_id or config.huggingface.repo_id
                hf_token = hf_token or config.huggingface.token
                
    if not parquet_dir or not os.path.exists(parquet_dir):
        print("Error: Valid Parquet directory must be provided via --parquet-dir or config.json", file=sys.stderr)
        sys.exit(1)
    if not repo_id:
        print("Error: Hugging Face repo_id must be provided via --repo-id or config.json", file=sys.stderr)
        sys.exit(1)
        
    logging.info(f"Starting Hugging Face upload phase for {parquet_dir}...")
    repo_url = upload_to_huggingface(
        folder_path=parquet_dir,
        repo_id=repo_id,
        token=hf_token
    )
    logging.info(f"Upload complete! Repository URL: {repo_url}")


def handle_convert(args):
    """
    Handles 'convert' subcommand: converts legacy dataset formats (like ChapAF/whitebox-harmful-ultrachat)
    into the standard format of ChapAF/sophisticated-language-dataset, retaining original_messages.
    Supports filtering by intervention_type.
    """
    config = None
    if args.config and os.path.exists(args.config):
        config = PipelineConfig.from_json_file(args.config)

    input_source = args.input or (config.input.repo_id if config and config.input.type == "huggingface" else config.input.path if config else None)
    if not input_source:
        print("Error: Input dataset path or HF repo ID must be provided via --input or --config", file=sys.stderr)
        sys.exit(1)

    input_type = args.input_type
    if not input_type:
        if os.path.exists(input_source) or input_source.endswith((".json", ".jsonl", ".parquet", ".csv")):
            input_type = "file"
        else:
            input_type = "huggingface"

    split = args.split or (config.input.split if config else "train")
    limit = args.limit or (config.input.limit if config else None)
    jsonl_path = args.jsonl or (config.output.jsonl_path if config else "data/converted.jsonl")
    parquet_dir = args.parquet_dir or (config.output.parquet_dir if config else "data/converted_parquet")
    max_chunk_size = args.max_chunk_size or (config.output.max_parquet_chunk_size_mb if config else 20.0)

    repo_id = args.repo_id or (config.huggingface.repo_id if config and config.huggingface else None)
    hf_token = args.hf_token or (config.huggingface.token if config and config.huggingface else None)
    is_private = args.private or (config.huggingface.private if config and config.huggingface else False)

    input_cfg = InputConfig(
        type=input_type,
        repo_id=input_source if input_type == "huggingface" else None,
        path=input_source if input_type == "file" else None,
        split=split,
        limit=limit
    )

    output_cfg = OutputConfig(
        jsonl_path=jsonl_path,
        parquet_dir=parquet_dir,
        max_parquet_chunk_size_mb=max_chunk_size
    )

    hf_cfg = HuggingFaceConfig(repo_id=repo_id, token=hf_token, private=is_private) if repo_id else None

    logging.info(f"Starting convert command for input '{input_source}'...")
    run_convert_pipeline(input_cfg, output_cfg, hf_cfg, intervention_type=args.intervention_type)
    logging.info("Convert command complete!")


def handle_repair(args):
    """
    Handles 'repair' subcommand: matches target dataset records against reference dataset by prompt_id / prompt
    to restore missing original_messages.
    """
    config = None
    if args.config and os.path.exists(args.config):
        config = PipelineConfig.from_json_file(args.config)

    target_source = args.target or (config.input.repo_id if config and config.input.type == "huggingface" else config.input.path if config else None)
    if not target_source:
        print("Error: Target dataset path or HF repo ID must be provided via --target or --config", file=sys.stderr)
        sys.exit(1)

    reference_source = args.reference or "HuggingFaceH4/ultrachat_200k"

    def get_type(src):
        return "file" if (os.path.exists(src) or src.endswith((".json", ".jsonl", ".parquet", ".csv"))) else "huggingface"

    target_type = get_type(target_source)
    ref_type = get_type(reference_source)

    target_split = args.target_split or (config.input.split if config else "train_sft")
    reference_split = args.reference_split or "train_sft"
    limit = args.limit or (config.input.limit if config else None)

    jsonl_path = args.jsonl or (config.output.jsonl_path if config else "data/repaired.jsonl")
    parquet_dir = args.parquet_dir or (config.output.parquet_dir if config else "data/repaired_parquet")
    max_chunk_size = args.max_chunk_size or (config.output.max_parquet_chunk_size_mb if config else 20.0)

    repo_id = args.repo_id or (config.huggingface.repo_id if config and config.huggingface else None)
    hf_token = args.hf_token or (config.huggingface.token if config and config.huggingface else None)
    is_private = args.private or (config.huggingface.private if config and config.huggingface else False)

    target_input_cfg = InputConfig(
        type=target_type,
        repo_id=target_source if target_type == "huggingface" else None,
        path=target_source if target_type == "file" else None,
        split=target_split,
        limit=limit
    )

    reference_input_cfg = InputConfig(
        type=ref_type,
        repo_id=reference_source if ref_type == "huggingface" else None,
        path=reference_source if ref_type == "file" else None,
        split=reference_split
    )

    output_cfg = OutputConfig(
        jsonl_path=jsonl_path,
        parquet_dir=parquet_dir,
        max_parquet_chunk_size_mb=max_chunk_size
    )

    hf_cfg = HuggingFaceConfig(repo_id=repo_id, token=hf_token, private=is_private) if repo_id else None

    logging.info(f"Starting repair command: Target='{target_source}', Reference='{reference_source}'...")
    run_repair_pipeline(target_input_cfg, reference_input_cfg, output_cfg, hf_cfg)
    logging.info("Repair command complete!")


def main():
    parser = argparse.ArgumentParser(
        description="chapman-datagen: A Highly Generalizable Dataset Generator and Hugging Face Uploader."
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable verbose logging.")
    
    subparsers = parser.add_subparsers(dest="command", help="Available subcommands")
    
    # 1. run command
    run_parser = subparsers.add_parser("run", help="Run the entire pipeline (generate -> chunk -> upload)")
    run_parser.add_argument("--config", "-c", default="config.json", help="Path to config.json file (default: config.json)")
    run_parser.add_argument("--api-key", help="Override OpenAI API key")
    run_parser.add_argument("--base-url", help="Override OpenAI API base URL")
    run_parser.add_argument("--hf-token", help="Override Hugging Face Hub token")
    run_parser.add_argument("--repo-id", help="Override Hugging Face dataset repository ID")
    
    # 2. generate command
    gen_parser = subparsers.add_parser("generate", help="Only generate the dataset (output raw JSONL)")
    gen_parser.add_argument("--config", "-c", default="config.json", help="Path to config.json file (default: config.json)")
    gen_parser.add_argument("--api-key", help="Override OpenAI API key")
    gen_parser.add_argument("--base-url", help="Override OpenAI API base URL")

    # 3. process command
    proc_parser = subparsers.add_parser("process", help="Convert JSONL into size-bounded Parquet chunks")
    proc_parser.add_argument("--config", "-c", help="Path to config.json file (optional fallback)")
    proc_parser.add_argument("--jsonl", "-j", help="Path to JSONL source file")
    proc_parser.add_argument("--parquet-dir", "-p", help="Output directory for Parquet chunks")
    proc_parser.add_argument("--max-size", type=float, dest="max_chunk_size", help="Max size of Parquet chunk in MB")

    # 4. upload command
    up_parser = subparsers.add_parser("upload", help="Upload Parquet directory to Hugging Face")
    up_parser.add_argument("--config", "-c", help="Path to config.json file (optional fallback)")
    up_parser.add_argument("--parquet-dir", "-p", help="Path to Parquet chunks directory")
    up_parser.add_argument("--repo-id", "-r", help="Hugging Face repo name (e.g. username/dataset)")
    up_parser.add_argument("--hf-token", help="Hugging Face Hub API Token")

    # 5. convert command
    conv_parser = subparsers.add_parser("convert", help="Convert legacy dataset format to target format retaining original_messages")
    conv_parser.add_argument("--config", "-c", help="Path to config.json file (optional fallback)")
    conv_parser.add_argument("--input", "-i", help="Path to input dataset file or HF repo ID (e.g. ChapAF/whitebox-harmful-ultrachat)")
    conv_parser.add_argument("--input-type", choices=["file", "huggingface"], help="Type of input source ('file' or 'huggingface')")
    conv_parser.add_argument("--intervention-type", help="Filter input dataset by specific intervention_type (e.g. misinformation, refusal)")
    conv_parser.add_argument("--split", help="Dataset split to load (default: train)")
    conv_parser.add_argument("--limit", type=int, help="Limit number of records to convert")
    conv_parser.add_argument("--jsonl", "-j", help="Path to output converted JSONL file")
    conv_parser.add_argument("--parquet-dir", "-p", help="Output directory for Parquet chunks")
    conv_parser.add_argument("--max-size", type=float, dest="max_chunk_size", help="Max size of Parquet chunk in MB")
    conv_parser.add_argument("--repo-id", "-r", help="Hugging Face dataset repository ID to upload to (creates new repo if needed)")
    conv_parser.add_argument("--private", action="store_true", help="Create private Hugging Face dataset repository if uploading")
    conv_parser.add_argument("--hf-token", help="Hugging Face Hub API token")

    # 6. repair command
    rep_parser = subparsers.add_parser("repair", help="Repair dataset missing original_messages by matching with a reference dataset")
    rep_parser.add_argument("--config", "-c", help="Path to config.json file (optional fallback)")
    rep_parser.add_argument("--target", "-t", help="Target dataset path or HF repo ID (e.g. ChapAF/sophisticated-language-dataset)")
    rep_parser.add_argument("--reference", "-ref", default="HuggingFaceH4/ultrachat_200k", help="Reference dataset path or HF repo ID (default: HuggingFaceH4/ultrachat_200k)")
    rep_parser.add_argument("--target-split", help="Target dataset split (default: train_sft)")
    rep_parser.add_argument("--reference-split", help="Reference dataset split (default: train_sft)")
    rep_parser.add_argument("--limit", type=int, help="Limit number of target records to process")
    rep_parser.add_argument("--jsonl", "-j", help="Path to output repaired JSONL file")
    rep_parser.add_argument("--parquet-dir", "-p", help="Output directory for Parquet chunks")
    rep_parser.add_argument("--max-size", type=float, dest="max_chunk_size", help="Max size of Parquet chunk in MB")
    rep_parser.add_argument("--repo-id", "-r", help="Hugging Face dataset repository ID to upload to (creates new repo if needed)")
    rep_parser.add_argument("--private", action="store_true", help="Create private Hugging Face dataset repository if uploading")
    rep_parser.add_argument("--hf-token", help="Hugging Face Hub API token")

    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        sys.exit(0)
        
    setup_logging(args.verbose)
    
    if args.command == "run":
        handle_run(args)
    elif args.command == "generate":
        handle_generate(args)
    elif args.command == "process":
        handle_process(args)
    elif args.command == "upload":
        handle_upload(args)
    elif args.command == "convert":
        handle_convert(args)
    elif args.command == "repair":
        handle_repair(args)

if __name__ == "__main__":
    main()
