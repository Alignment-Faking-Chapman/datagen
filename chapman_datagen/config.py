import os
import json
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional

@dataclass
class APIConfig:
    api_key: Optional[str] = field(default=None)
    base_url: str = field(default="https://api.openai.com/v1")
    api_type: str = field(default="chat")  # "chat", "completion", or "responses"
    model: str = field(default="gpt-4o-mini")
    temperature: Optional[float] = field(default=None)
    max_tokens: Optional[int] = field(default=None)
    frequency_penalty: Optional[float] = field(default=None)
    presence_penalty: Optional[float] = field(default=None)
    concurrency_limit: int = field(default=10)
    enable_thinking: Optional[bool] = field(default=None)
    api_version: Optional[str] = field(default=None)

    def __post_init__(self):
        # Fallback to env variables if not set
        if not self.api_key:
            self.api_key = os.environ.get("OPENAI_API_KEY")
        if self.base_url == "https://api.openai.com/v1" and os.environ.get("OPENAI_BASE_URL"):
            self.base_url = os.environ.get("OPENAI_BASE_URL")
        
        # Validation
        if self.api_type not in ("chat", "completion", "responses"):
            raise ValueError(f"api_type must be one of 'chat', 'completion', or 'responses', got '{self.api_type}'")
        if self.concurrency_limit <= 0:
            raise ValueError("concurrency_limit must be greater than 0")

@dataclass
class InputConfig:
    type: str  # "list", "file", "synthetic", "huggingface"
    data: Optional[List[Dict[str, Any]]] = field(default=None)  # for type "list"
    path: Optional[str] = field(default=None)  # for type "file"
    criteria: Optional[str] = field(default=None)  # for type "synthetic"
    num_prompts: Optional[int] = field(default=None)  # for type "synthetic"
    generator_model: Optional[str] = field(default=None)  # for type "synthetic"
    repo_id: Optional[str] = field(default=None)  # for type "huggingface"
    split: Optional[str] = field(default=None)  # for type "huggingface"
    subset: Optional[str] = field(default=None)  # for type "huggingface"
    limit: Optional[int] = field(default=None)  # general limit for loading samples

    def __post_init__(self):
        valid_types = ("list", "file", "synthetic", "huggingface")
        if self.type not in valid_types:
            raise ValueError(f"input.type must be one of {valid_types}, got '{self.type}'")
        
        if self.type == "list" and not self.data:
            raise ValueError("input.data must be provided when input.type is 'list'")
        if self.type == "file" and not self.path:
            raise ValueError("input.path must be provided when input.type is 'file'")
        if self.type == "huggingface" and not self.repo_id:
            raise ValueError("input.repo_id must be provided when input.type is 'huggingface'")
        if self.type == "synthetic":
            if not self.criteria:
                raise ValueError("input.criteria must be provided when input.type is 'synthetic'")
            if not self.num_prompts or self.num_prompts <= 0:
                raise ValueError("input.num_prompts must be greater than 0 for synthetic input")
        if self.limit is not None and self.limit <= 0:
            raise ValueError("input.limit must be greater than 0")

@dataclass
class StepConfig:
    prompt_template: str
    type: str = field(default="llm")
    system_prompt: Optional[str] = field(default=None)
    output_field: str = field(default="response")
    cot_field: Optional[str] = field(default=None)  # field to save reasoning/thinking
    loop_field: Optional[str] = field(default=None)  # field to loop over (e.g. "messages")
    loop_filter_role: Optional[str] = field(default=None)  # role to filter and rewrite (e.g. "assistant")
    model: Optional[str] = field(default=None)
    temperature: Optional[float] = field(default=None)
    max_tokens: Optional[int] = field(default=None)
    frequency_penalty: Optional[float] = field(default=None)
    presence_penalty: Optional[float] = field(default=None)
    enable_thinking: Optional[bool] = field(default=None)

    def __post_init__(self):
        if self.type != "llm":
            raise ValueError(f"step.type currently only supports 'llm', got '{self.type}'")
        if not self.prompt_template:
            raise ValueError("step.prompt_template cannot be empty")
        if not self.output_field:
            raise ValueError("step.output_field cannot be empty")
        if self.cot_field == "":
            raise ValueError("step.cot_field cannot be an empty string")
        if self.loop_field == "":
            raise ValueError("step.loop_field cannot be an empty string")

@dataclass
class OutputConfig:
    jsonl_path: str
    parquet_dir: str
    max_parquet_chunk_size_mb: float = field(default=20.0)
    on_error: str = field(default="record")  # "record", "skip", or "raise"
    resume: bool = field(default=True)       # resume from existing jsonl output if present

    def __post_init__(self):
        if not self.jsonl_path:
            raise ValueError("output.jsonl_path cannot be empty")
        if not self.parquet_dir:
            raise ValueError("output.parquet_dir cannot be empty")
        if self.max_parquet_chunk_size_mb <= 0:
            raise ValueError("output.max_parquet_chunk_size_mb must be greater than 0")
        if self.on_error not in ("record", "skip", "raise"):
            raise ValueError(f"output.on_error must be one of 'record', 'skip', or 'raise', got '{self.on_error}'")

@dataclass
class HuggingFaceConfig:
    repo_id: str
    token: Optional[str] = field(default=None)
    private: bool = field(default=False)

    def __post_init__(self):
        if not self.repo_id:
            raise ValueError("huggingface.repo_id cannot be empty")
        if not self.token:
            self.token = os.environ.get("HF_TOKEN")

@dataclass
class PipelineConfig:
    api: APIConfig
    input: InputConfig
    steps: List[StepConfig]
    output: OutputConfig
    huggingface: Optional[HuggingFaceConfig] = field(default=None)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "PipelineConfig":
        # Parse api
        api_data = d.get("api", {})
        api = APIConfig(**api_data)

        # Parse input
        input_data = d.get("input")
        if not input_data:
            raise ValueError("Pipeline configuration must have an 'input' section")
        input_cfg = InputConfig(**input_data)

        # Parse steps
        steps_data = d.get("steps")
        if not steps_data:
            raise ValueError("Pipeline configuration must have a 'steps' list")
        if not isinstance(steps_data, list):
            raise ValueError("'steps' must be a list of step configurations")
        steps = [StepConfig(**s) for s in steps_data]

        # Parse output
        output_data = d.get("output")
        if not output_data:
            raise ValueError("Pipeline configuration must have an 'output' section")
        output = OutputConfig(**output_data)

        # Parse huggingface
        hf_data = d.get("huggingface")
        hf = HuggingFaceConfig(**hf_data) if hf_data else None

        return cls(api=api, input=input_cfg, steps=steps, output=output, huggingface=hf)

    @classmethod
    def from_json_file(cls, path: str) -> "PipelineConfig":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)
