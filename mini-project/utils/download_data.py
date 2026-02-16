import zipfile
import requests
from pathlib import Path
from tqdm.auto import tqdm

from .logger import logger

def download_data(
    output_dir: Path,
    data_url: str = "",
    prefix: str = "pizza_steak_sushi",
):
    """
    Download data from a URL and unzip it to the specified output directory.
    If the data already exists, it will skip the download and unzip steps.
    
    Args:
    output_dir (Path): The directory where the data should be downloaded and unzipped.
    data_url (str): The URL from which to download the data.
    prefix (str): The prefix of the downloaded file (used to check if the data already exists).
    
    Returns: Path: The path to the downloaded data.
    """
    dowload_data_part = output_dir / prefix

    if dowload_data_part.is_dir():
        logger.debug(f"{dowload_data_part} already exists, skipping download.")
    else:
        logger.info(f"Downloading data from {data_url} to {dowload_data_part}...")
        response = requests.get(data_url, stream=True)
        total_size = int(response.headers.get('content-length', 0))
        
        with open(dowload_data_part, "wb") as f, tqdm(
            desc=prefix,
            total=total_size,
            unit='iB',
            unit_scale=True,
            unit_divisor=1024,
        ) as pbar:
            for chunk in response.iter_content(chunk_size=8192):
                size = f.write(chunk)
                pbar.update(size)
        logger.info(f"Data downloaded successfully to {dowload_data_part}.")
        
        # Unzip the downloaded file
        with zipfile.ZipFile(dowload_data_part, 'r') as zip_ref:
            zip_ref.extractall(dowload_data_part.parent)
        logger.info(f"Data unzipped successfully to {dowload_data_part.parent}.")
        
    return dowload_data_part
