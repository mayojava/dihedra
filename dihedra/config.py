"""Configuration names, with compatibility for existing Lattice environments."""

import os


def env(name, default=None):
    """Prefer DIHEDRA_* settings while accepting their legacy LATTICE_* names."""
    legacy = name.replace("DIHEDRA_", "LATTICE_", 1)
    return os.environ.get(name, os.environ.get(legacy, default))


def generation_defaults():
    """Startup defaults, overridable per run; neither setting is a hard ceiling."""
    values = {}
    for field, variable, default, multiplier in [
        ("context_length", "DIHEDRA_CONTEXT_LENGTH", 4096, 1),
        ("max_new_tokens", "DIHEDRA_MAX_NEW_TOKENS", 64, 1),
        ("attention_context_length", "DIHEDRA_ATTENTION_CONTEXT_LENGTH", 128, 1),
        ("attention_max_bytes", "DIHEDRA_ATTENTION_MEMORY_MIB", 64, 1024**2),
    ]:
        raw = env(variable, str(default))
        try:
            value = int(raw)
            if value <= 0:
                raise ValueError
        except (ValueError, TypeError) as exc:
            raise ValueError(
                f"{variable} must be a positive integer; got {raw!r}."
            ) from exc
        values[field] = value * multiplier
    return values


def context_window(model_config, requested):
    """Respect an architecture's declared limit, without adding an application cap."""
    if isinstance(requested, bool) or not isinstance(requested, int) or requested <= 0:
        raise ValueError("context_length must be a positive integer.")
    for name in (
        "max_position_embeddings",
        "n_positions",
        "max_sequence_length",
        "seq_length",
        "context_length",
        "n_ctx",
    ):
        declared = model_config.get(name)
        if (
            isinstance(declared, int)
            and not isinstance(declared, bool)
            and declared > 0
        ):
            return min(requested, declared)
    return requested
