"""Baixa a base pública Olist para data/raw sem versionar dados no Git."""

from pathlib import Path
import shutil

import kagglehub


def main() -> None:
    downloaded_path = Path(kagglehub.dataset_download("olistbr/brazilian-ecommerce"))
    destination = Path("data/raw")
    destination.mkdir(parents=True, exist_ok=True)
    for csv_file in downloaded_path.glob("*.csv"):
        shutil.copy2(csv_file, destination / csv_file.name)
    print(f"Arquivos copiados para {destination}")


if __name__ == "__main__":
    main()
