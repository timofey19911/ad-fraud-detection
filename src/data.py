from pathlib import Path
import pandas as pd

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "raw" / "fake_job_postings.csv"


def load_raw_data(path: Path = DATA_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Файл датасета не найден: {path}")
    return pd.read_csv(path)


def inspect_dataset() -> None:
    df = load_raw_data()
    print(f"Размер датасета: {df.shape[0]} строк, {df.shape[1]} колонок")
    print(f"Доля фрода (fraudulent=1): {df['fraudulent'].mean() * 100:.2f}% ({df['fraudulent'].sum()} из {len(df)})")
    print("\n=== Типы данных и доля пропусков ===")
    summary = pd.DataFrame({
        "dtype": df.dtypes,
        "missing_pct": (df.isna().mean() * 100).round(1),
        "n_unique": df.nunique(),
    })
    print(summary.to_string())


if __name__ == "__main__":
    inspect_dataset()
