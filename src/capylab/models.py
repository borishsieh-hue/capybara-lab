"""Model profiles: one YAML file per model under ``configs/models/``.

A profile names the platform and holds the ``llm`` settings (and token ``rates``) needed to
reach one model. ``--llm <name>`` on ``capylab pilot`` and ``capylab run`` merges the profile
into the experiment config, so switching models or platforms means changing one name.
``capylab models --check`` asks each platform's ``/models`` endpoint whether the model is
listed; it sends no completion request and costs nothing.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import httpx
import yaml

from capylab.config import LLMConfig

_REPO_DIR = Path(__file__).resolve().parents[2] / "configs" / "models"


def profiles_dir() -> Path:
    """``$CAPYLAB_MODELS_DIR``, else ``./configs/models``, else the repository's copy."""
    env = os.environ.get("CAPYLAB_MODELS_DIR")
    if env:
        return Path(env)
    local = Path.cwd() / "configs" / "models"
    return local if local.is_dir() else _REPO_DIR


def available() -> list[str]:
    folder = profiles_dir()
    return sorted(p.stem for p in folder.glob("*.yaml")) if folder.is_dir() else []


def profile_path(name: str) -> Path:
    if name.endswith((".yaml", ".yml")) or "/" in name or os.sep in name:
        path = Path(name)
    else:
        path = profiles_dir() / f"{name}.yaml"
    if not path.is_file():
        names = ", ".join(available()) or "none"
        raise ValueError(f"unknown model profile {name!r}; available: {names}")
    return path


@dataclass(frozen=True)
class Profile:
    name: str
    platform: str
    group: str | None
    llm: dict
    rates: tuple[float, float] | None

    @property
    def model(self) -> str:
        return str(self.llm.get("model", ""))

    @property
    def key_env(self) -> str | None:
        return LLMConfig.model_validate(self.llm).api_key_env


def load_profile(name: str) -> Profile:
    path = profile_path(name)
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict) or not isinstance(data.get("llm"), dict):
        raise ValueError(f"{path}: a model profile needs an 'llm' mapping")
    extra = set(data) - {"platform", "group", "rates", "llm"}
    if extra:
        raise ValueError(f"{path}: unknown keys {sorted(extra)}")
    LLMConfig.model_validate(data["llm"])  # fail early on a bad profile
    rates = data.get("rates")
    return Profile(
        name=path.stem,
        platform=str(data.get("platform", "")),
        group=data.get("group"),
        llm=dict(data["llm"]),
        rates=tuple(rates) if rates else None,
    )


def apply_profile(data: dict, profile: Profile, *, with_rates: bool) -> dict:
    """Merge a profile into a config mapping. Profile keys win; other llm keys are kept.

    ``parameters`` is replaced as a whole so one model's switches never reach another.
    """
    merged = dict(data)
    llm = {k: v for k, v in (merged.get("llm") or {}).items() if k != "parameters"}
    llm.update(profile.llm)
    merged["llm"] = llm
    if with_rates and profile.rates is not None:
        merged["rates"] = list(profile.rates)
    return merged


@dataclass(frozen=True)
class CheckResult:
    profile: str
    ok: bool
    detail: str


def check(profile: Profile, *, client: httpx.Client | None = None) -> CheckResult:
    """Is the profile's model listed at ``<base_url>/models``? No completion is requested."""
    cfg = LLMConfig.model_validate(profile.llm)
    if cfg.provider != "openai_compat":
        return CheckResult(profile.name, False, f"cannot check provider {cfg.provider}")
    headers = {}
    if cfg.api_key_env:
        key = os.environ.get(cfg.api_key_env)
        if not key:
            return CheckResult(profile.name, False, f"{cfg.api_key_env} is not set")
        headers["Authorization"] = f"Bearer {key}"
    url = cfg.base_url.rstrip("/") + "/models"
    want = cfg.model or ""
    own = client is None
    http = client or httpx.Client(timeout=30.0)
    try:
        status, ids = _list(http, url, headers, None)
        if status == 200 and not _listed(ids, want):
            # Large catalogues (Featherless) return a partial list; search by name instead.
            # Platforms that ignore the parameter return the same list again.
            status, ids = _list(http, url, headers, {"q": want.rsplit("/", 1)[-1]})
    except httpx.HTTPError as exc:
        return CheckResult(profile.name, False, f"cannot reach {url} ({type(exc).__name__})")
    finally:
        if own:
            http.close()
    if status in (401, 403):
        return CheckResult(profile.name, False, f"HTTP {status}: key rejected")
    if status == -1:
        return CheckResult(profile.name, False, "the /models reply is not JSON")
    if status != 200:
        return CheckResult(profile.name, False, f"HTTP {status} from {url}")
    if _listed(ids, want):
        return CheckResult(profile.name, True, "listed")
    if not ids:
        return CheckResult(profile.name, False, "the platform returned no model list")
    return CheckResult(
        profile.name,
        False,
        f"{want} is not in this platform's model list (some lists are incomplete; "
        "a smoke run confirms)",
    )


def _list(http: httpx.Client, url: str, headers: dict, params: dict | None) -> tuple[int, set[str]]:
    response = http.get(url, headers=headers, params=params)
    if response.status_code != 200:
        return response.status_code, set()
    try:
        body = response.json()
    except ValueError:
        return -1, set()
    items = body.get("data", body) if isinstance(body, dict) else body
    if not isinstance(items, list):
        return 200, set()
    return 200, {str(m.get("id", "")) for m in items if isinstance(m, dict)}


def _listed(ids: set[str], want: str) -> bool:
    return any(i == want or i.endswith("/" + want) for i in ids)
