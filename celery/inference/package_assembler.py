"""Serialize XenotelomeraseDesignPackage to plain dict for JSON APIs."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any


def package_to_dict(pkg: Any) -> dict[str, Any]:
    d = asdict(pkg) if hasattr(pkg, "__dataclass_fields__") else dict(pkg.__dict__)
    return {k: v for k, v in d.items() if not hasattr(v, "detach")}
