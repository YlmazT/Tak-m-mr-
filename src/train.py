from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from .data import generate_synthetic_tool_life_data
from .model import TARGET, build_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Takım ömrü tahmin modeli eğitimi")
    parser.add_argument("--samples", type=int, default=1200, help="Üretilecek veri sayısı")
    parser.add_argument("--test-size", type=float, default=0.2, help="Test oranı")
    parser.add_argument("--seed", type=int, default=42, help="Rastgelelik tohumu")
    parser.add_argument(
        "--model-out",
        type=Path,
        default=Path("artifacts/model.joblib"),
        help="Kaydedilecek model yolu",
    )
    parser.add_argument(
        "--metrics-out",
        type=Path,
        default=Path("artifacts/metrics.json"),
        help="Kaydedilecek metrik dosyası",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = generate_synthetic_tool_life_data(n_samples=args.samples, random_state=args.seed)

    x = df.drop(columns=[TARGET])
    y = df[TARGET]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=args.test_size,
        random_state=args.seed,
    )

    pipeline = build_pipeline(random_state=args.seed)
    pipeline.fit(x_train, y_train)

    preds = pipeline.predict(x_test)
    metrics = {
        "mae": mean_absolute_error(y_test, preds),
        "rmse": mean_squared_error(y_test, preds, squared=False),
        "r2": r2_score(y_test, preds),
    }

    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(pipeline, args.model_out)
    args.metrics_out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("Eğitim tamamlandı")
    print(f"Model: {args.model_out}")
    print(f"Metrikler: {args.metrics_out}")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
