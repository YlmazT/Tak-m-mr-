from __future__ import annotations

import numpy as np
import pandas as pd


COOLANT_TYPES = ["dry", "emulsion", "oil"]
TOOL_MATERIALS = ["hss", "carbide", "ceramic"]


def generate_synthetic_tool_life_data(
    n_samples: int = 1000,
    random_state: int = 42,
) -> pd.DataFrame:
    """Takım ömrü tahmini için sentetik veri üretir."""
    rng = np.random.default_rng(random_state)

    cutting_speed = rng.uniform(80, 350, n_samples)  # m/min
    feed_rate = rng.uniform(0.05, 0.45, n_samples)  # mm/rev
    depth_of_cut = rng.uniform(0.2, 4.0, n_samples)  # mm
    hardness = rng.uniform(120, 420, n_samples)  # HB

    coolant_type = rng.choice(COOLANT_TYPES, n_samples, p=[0.30, 0.55, 0.15])
    tool_material = rng.choice(TOOL_MATERIALS, n_samples, p=[0.25, 0.6, 0.15])

    coolant_factor = np.select(
        [coolant_type == "dry", coolant_type == "emulsion", coolant_type == "oil"],
        [0.88, 1.05, 1.12],
        default=1.0,
    )
    tool_factor = np.select(
        [tool_material == "hss", tool_material == "carbide", tool_material == "ceramic"],
        [0.80, 1.08, 1.12],
        default=1.0,
    )

    # Basitleştirilmiş fiziksel sezgi: hız / ilerleme / derinlik / sertlik arttıkça ömür düşer.
    base_life = (
        650
        * (cutting_speed / 180) ** (-0.72)
        * (feed_rate / 0.2) ** (-0.35)
        * (depth_of_cut / 1.5) ** (-0.22)
        * (hardness / 240) ** (-0.48)
        * coolant_factor
        * tool_factor
    )

    noise = rng.normal(1.0, 0.08, n_samples)
    tool_life_min = np.clip(base_life * noise, a_min=5, a_max=None)

    return pd.DataFrame(
        {
            "cutting_speed_m_min": cutting_speed,
            "feed_mm_rev": feed_rate,
            "depth_of_cut_mm": depth_of_cut,
            "material_hardness_hb": hardness,
            "coolant_type": coolant_type,
            "tool_material": tool_material,
            "tool_life_min": tool_life_min,
        }
    )
