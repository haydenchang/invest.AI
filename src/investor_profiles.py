from __future__ import annotations

import os

class InvestorProfileStore:
    def __init__(self, investors_dir: str = "investors") -> None:
        # Resolve investors_dir relative to the project root (where app.py lives)
        base_dir = os.path.dirname(os.path.abspath(__file__))   # .../src
        project_root = os.path.dirname(base_dir)                # .../
        self.investors_dir = investors_dir
        self.investors_dir_abs = (
            investors_dir if os.path.isabs(investors_dir)
            else os.path.join(project_root, investors_dir)
        )

    def load_profile(self, investor: str) -> str:
        path = os.path.join(self.investors_dir_abs, investor, "profile.txt")
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing investor profile: {path}")
        with open(path, "r", encoding="utf-8") as f:
            text = f.read().strip()
        if not text:
            raise ValueError(f"Investor profile is empty: {path}")
        return text
