"""Neutral route labels and legacy-value normalization (standard library only).

Kept free of third-party imports so config loading works in a dependency-free install.
"""

from __future__ import annotations

from hashlib import sha256
from typing import Literal, get_args

ProfileName = Literal["personal-cli", "metered-api", "unknown"]
SUBSCRIPTION_PROFILE, METERED_API_ROUTE, _UNKNOWN_PROFILE = get_args(ProfileName)
AZURE_OPENAI_ROUTE = "azure-openai"
PROFILE_CONFIG_NAMES: dict[str, ProfileName] = {
    "subscription": SUBSCRIPTION_PROFILE,
    METERED_API_ROUTE: METERED_API_ROUTE,
}

_LEGACY_ROUTE_FINGERPRINTS = {
    "65d88c1441df18c5ea7176e241a7e79642129bcfed2317638b286a48c9c663b9": AZURE_OPENAI_ROUTE,
    "c6ae446e51a51da1315f3c0695b3e8d3a282fb8abdb8f3054df0649215c1640f": METERED_API_ROUTE,
}


def normalize_route_label(name: str) -> str:
    """Translate a historical route label to its current name, matched by fingerprint so the former names stay out of source."""
    fingerprint = sha256(name.encode("utf-8", errors="surrogatepass")).hexdigest()
    return _LEGACY_ROUTE_FINGERPRINTS.get(fingerprint, name)


def normalize_profile_name(name: str) -> ProfileName:
    """Return the shared billing profile for a configured or historical name."""
    normalized = normalize_route_label(name)
    if normalized == SUBSCRIPTION_PROFILE:
        return SUBSCRIPTION_PROFILE
    return PROFILE_CONFIG_NAMES.get(normalized, _UNKNOWN_PROFILE)
