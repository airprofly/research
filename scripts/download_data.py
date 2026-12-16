"""Download ETT benchmark CSVs into data/ETT."""

from pathlib import Path
from urllib.request import urlretrieve

from loguru import logger

ETT_FILES = ("ETTh1.csv", "ETTh2.csv", "ETTm1.csv", "ETTm2.csv")
BASE_URL = "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/"


def main() -> None:
    """Download missing ETT CSV files into ``data/ETT``."""
    target_dir = Path(__file__).resolve().parent.parent.joinpath("data", "ETT")
    target_dir.mkdir(parents=True, exist_ok=True)
    for name in ETT_FILES:
        target = target_dir.joinpath(name)
        if target.exists():
            logger.info(f"skip existing: {target}")
            continue
        url = BASE_URL + name
        logger.info(f"downloading {url} -> {target}")
        urlretrieve(url, target)
    logger.warning(
        "Weather dataset: place weather.csv under data/weather/ manually "
        "(TSLib benchmark file)."
    )


if __name__ == "__main__":
    main()
