import os
import logging
from typing import Optional
from huggingface_hub import HfApi

logger = logging.getLogger(__name__)

def upload_to_huggingface(
    folder_path: str,
    repo_id: str,
    token: Optional[str] = None,
    private: bool = False
) -> str:
    """
    Creates/updates a Hugging Face dataset repository and uploads all files in `folder_path` to it.
    Returns the URL of the uploaded repository.
    """
    # Hugging Face Hub token resolution
    # If not explicitly provided, HfApi will default to HF_TOKEN env variable or local cache
    api = HfApi(token=token)

    logger.info(f"Authenticating and checking/creating Hugging Face dataset repository: {repo_id}")
    try:
        api.create_repo(
            repo_id=repo_id,
            repo_type="dataset",
            private=private,
            exist_ok=True
        )
    except Exception as e:
        logger.error(f"Failed to create/verify Hugging Face repository {repo_id}: {e}")
        raise ValueError(f"Hugging Face repository verification failed: {e}")

    logger.info(f"Uploading files from directory {folder_path} to HF dataset repo {repo_id}...")
    try:
        api.upload_folder(
            folder_path=folder_path,
            repo_id=repo_id,
            repo_type="dataset",
            delete_patterns="*.parquet",
        )
    except Exception as e:
        logger.error(f"Failed to upload folder {folder_path} to Hugging Face: {e}")
        raise ValueError(f"Hugging Face upload failed: {e}")

    repo_url = f"https://huggingface.co/datasets/{repo_id}"
    logger.info(f"Successfully uploaded dataset to: {repo_url}")
    return repo_url
