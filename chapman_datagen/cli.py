import os
import sys
import argparse
import logging
import asyncio

from chapman_datagen.config import PipelineConfig
from chapman_datagen.pipeline import run_pipeline, run_generation_pipeline_async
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

if __name__ == "__main__":
    main()
