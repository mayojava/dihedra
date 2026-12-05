"""Quantize one tensor in memory to show what rounding to fewer bits does to it.

Nothing is written to disk. The rounding is done by the gguf library, the reference
implementation of these formats, so the numbers are what a GGUF file would hold.
"""

import math

import gguf
import numpy as np
from gguf import GGMLQuantizationType as Kind
from gguf import quants

from .catalog import ModelError

# id -> (type, lowest and highest code or None, has a shared minimum, scale stored last, how it works)
FORMATS = {
    "F16": (
        Kind.F16,
        None,
        False,
        False,
        "Every weight becomes a 16-bit float of its own. Nothing is shared between "
        "weights, and the error is usually too small to matter.",
    ),
    "Q8_0": (
        Kind.Q8_0,
        (-127, 127),
        False,
        False,
        "Each block of 32 weights shares one scale. A weight is stored as a whole "
        "number of steps of that scale, from -127 to 127.",
    ),
    "Q5_1": (
        Kind.Q5_1,
        (0, 31),
        True,
        False,
        "Each block of 32 weights shares a scale and a minimum. A weight is one of "
        "32 evenly spaced values starting at the minimum.",
    ),
    "Q5_0": (
        Kind.Q5_0,
        (-16, 15),
        False,
        False,
        "Each block of 32 weights shares one scale. A weight is one of 32 steps of "
        "it, centred on zero.",
    ),
    "Q4_1": (
        Kind.Q4_1,
        (0, 15),
        True,
        False,
        "Each block of 32 weights shares a scale and a minimum. A weight is one of "
        "16 evenly spaced values starting at the minimum.",
    ),
    "Q4_0": (
        Kind.Q4_0,
        (-8, 7),
        False,
        False,
        "Each block of 32 weights shares one scale. A weight is one of 16 steps of "
        "it, centred on zero. The largest weight in the block sets the scale.",
    ),
    "TQ2_0": (
        Kind.TQ2_0,
        (-1, 1),
        False,
        True,
        "Each block of 256 weights shares one scale, and a weight can only be "
        "-scale, 0 or +scale. Made for models trained to be ternary; ordinary "
        "weights lose most of their detail.",
    ),
}
BINS = 64
# Elements quantized per step of the scan.
CHUNK = 1 << 21


def formats():
    """The formats the lab offers, with the storage each one really takes."""
    listed = []
    for name, (kind, codes, minimum, _, how) in FORMATS.items():
        block, size = gguf.GGML_QUANT_SIZES[kind]
        listed.append(
            {
                "id": name,
                "block": block,
                "bits_per_weight": size * 8 / block,
                "levels": None if codes is None else codes[1] - codes[0] + 1,
                "shared_minimum": minimum,
                "how": how,
            }
        )
    return listed


def round_trip(values, kind):
    return quants.dequantize(quants.quantize(values, kind), kind)


def stored_bits(tensor):
    """Bits per weight of the tensor as it is stored now, when the type says."""
    name = str(tensor.get("dtype", "")).upper()
    if name in Kind.__members__:
        block, size = gguf.GGML_QUANT_SIZES[Kind[name]]
        return size * 8 / block
    plain = {"F64": 64, "F32": 32, "F16": 16, "BF16": 16, "I8": 8, "U8": 8}
    return plain.get(name)


def lines_of(tensor):
    """Shape of the slice as rows that blocks run along. A vector is one row."""
    vector = len(tensor["shape"]) <= 1
    if vector:
        return 1, tensor["rows"], True
    return tensor["rows"], tensor["cols"], False


def read_lines(catalog, tensor, start, count, width, vector, prefix):
    if vector:
        return catalog.read(tensor, 0, 0, width, 1, prefix).reshape(1, width)
    return catalog.read(tensor, start, 0, count, width, prefix)


def block_view(values, name):
    """One block before and after: its values, its shared scale and the grid it snaps to."""
    kind, codes, minimum, scale_last, _ = FORMATS[name]
    values = np.ascontiguousarray(values, dtype=np.float32).reshape(1, -1)
    packed = quants.quantize(values, kind)
    restored = quants.dequantize(packed, kind).reshape(-1)
    view = {
        "values": values.reshape(-1).tolist(),
        "restored": restored.tolist(),
        "scale": None,
        "minimum": None,
        "grid": None,
        "codes": None,
    }
    if codes is None:
        return view
    raw = np.frombuffer(packed.tobytes(), dtype=np.float16)
    scale = float(raw[-1] if scale_last else raw[0])
    offset = float(raw[1]) if minimum else 0.0
    view["scale"], view["minimum"] = scale, offset if minimum else None
    view["grid"] = sorted(
        scale * code + offset for code in range(codes[0], codes[1] + 1)
    )
    if scale:
        view["codes"] = np.rint((restored - offset) / scale).astype(int).tolist()
    else:
        view["codes"] = [0] * restored.size
    return view


def widen(counts, limit, needed):
    """Double the histogram's range until it covers the largest error seen so far."""
    while needed > limit:
        merged = counts.reshape(BINS // 2, 2).sum(axis=1)
        counts = np.zeros(BINS, dtype=np.int64)
        counts[BINS // 4 : BINS // 4 * 3] = merged
        limit *= 2
    return counts, limit


def scan(catalog, tensor, kind, lines, width, vector, prefix):
    """Round the whole slice, a chunk of rows at a time, and measure what moved."""
    block, block_bytes = gguf.GGML_QUANT_SIZES[kind]
    elements = lines * width
    square_error = square_value = absolute = 0.0
    largest, changed = 0.0, 0
    worst = (-1.0, 0, 0)
    counts, limit = np.zeros(BINS, dtype=np.int64), None
    step = max(1, CHUNK // width)
    for start in range(0, lines, step):
        count = min(step, lines - start)
        values = read_lines(catalog, tensor, start, count, width, vector, prefix)
        values = np.ascontiguousarray(values, dtype=np.float32)
        if not np.isfinite(values).all():
            raise ModelError(
                "This tensor holds values that are not finite numbers, so its "
                "rounding error cannot be measured."
            )
        error = (round_trip(values, kind) - values).astype(np.float64)
        squared = error * error
        square_error += float(squared.sum())
        square_value += float(np.square(values, dtype=np.float64).sum())
        absolute += float(np.abs(error).sum())
        changed += int(np.count_nonzero(error))
        peak = float(np.abs(error).max())
        largest = max(largest, peak)
        per_block = squared.reshape(count, width // block, block).sum(axis=2)
        at = int(per_block.argmax())
        if per_block.flat[at] > worst[0]:
            worst = (
                float(per_block.flat[at]),
                start + at // per_block.shape[1],
                (at % per_block.shape[1]) * block,
            )
        if peak:
            if limit is None:
                limit = peak
            counts, limit = widen(counts, limit, peak)
            counts += np.histogram(error, bins=BINS, range=(-limit, limit))[0]
        else:
            counts[BINS // 2] += error.size
    return {
        "bytes": math.ceil(elements / block) * block_bytes,
        "error": {
            "rms": math.sqrt(square_error / elements),
            "mean_abs": absolute / elements,
            "max_abs": largest,
            # Size of the typical error next to the size of a typical weight.
            "relative": math.sqrt(square_error / square_value)
            if square_value
            else None,
            "signal_to_noise_db": 10 * math.log10(square_value / square_error)
            if square_error and square_value
            else None,
            "changed": changed,
        },
        "histogram": {"limit": limit or 0.0, "counts": counts.tolist()},
        # Where the selection has to move to show the block with the most error.
        "worst_block": {"row": worst[2], "col": 0}
        if vector
        else {"row": worst[1], "col": worst[2]},
    }


def preview(catalog, tensor_id, name, row=0, col=0, prefix=None, summary=True):
    """Quantize one chosen block of a tensor and, for a summary, all of it."""
    if name not in FORMATS:
        raise ModelError("Choose one of the listed formats.")
    tensor = catalog.tensor(tensor_id)
    kind = FORMATS[name][0]
    block = gguf.GGML_QUANT_SIZES[kind][0]
    lines, width, vector = lines_of(tensor)
    result = {
        "format": next(item for item in formats() if item["id"] == name),
        "scope": "entire tensor"
        if len(tensor["shape"]) <= 2
        else "selected final-two-axis slice",
        "requantized": bool(tensor.get("quantized")),
        "elements": lines * width,
        "stored_bits_per_weight": stored_bits(tensor),
        "applies": width % block == 0,
        "reason": None,
        "note": None,
    }
    if not result["applies"]:
        result["reason"] = (
            f"{name} stores weights in blocks of {block} along a row, and this "
            f"tensor's rows are {width} long. llama.cpp keeps a tensor like this "
            "at full precision instead of quantizing it."
        )
        return result
    if vector:
        result["note"] = (
            "llama.cpp leaves one-dimensional tensors like this one at full "
            "precision. The lab rounds it anyway, so you can see what would happen."
        )
    elif result["requantized"]:
        result["note"] = (
            f"This tensor is already quantized ({tensor['dtype']}). The lab starts "
            "from its restored values, so the error shown is on top of the error "
            "it already has."
        )
    # The block holding the selected weight. A vector's position runs along its one row.
    line, position = (0, row) if vector else (row, col)
    if line >= lines or position >= width:
        raise ModelError("Coordinates are outside this tensor.")
    first = position // block * block
    span = min(32 if block == 1 else block, width - first)
    shown = read_lines(catalog, tensor, line, 1, width, vector, prefix)
    result["block"] = {
        "row": line,
        "start": first,
        "length": span,
        "selected": position - first,
        **block_view(shown[0, first : first + span], name),
    }
    if summary:
        result.update(scan(catalog, tensor, kind, lines, width, vector, prefix))
    return result
