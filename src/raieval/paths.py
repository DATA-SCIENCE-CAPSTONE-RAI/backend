"""Every filesystem location the backend uses. Import from here; never hard-code paths."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config"
DATA = ROOT / "data"                     # gitignored: downloaded releases and caches
RELEASES = DATA / "releases"             # one folder per release, e.g. data/releases/v1.0
CACHE = DATA / "cache"                   # e.g. WildGuardTest prompts fetched with your HF token
EXAMPLES = ROOT / "examples" / "releases"   # the committed demo release


def release_dir(release: str) -> Path:
    """data/releases/<release>, else the bundled example of that name (e.g. "demo")."""
    local = RELEASES / release
    if local.exists() or not (EXAMPLES / release).exists():
        return local
    return EXAMPLES / release
