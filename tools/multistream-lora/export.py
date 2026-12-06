#!/usr/bin/env python3
"""Pass-specific LoRA export into native IMSA0001 multistream adapters.

``export_imsa`` extends a Work157 readout sidecar (or an empty archive) with one
trainable LoRA pair ``layers.<physical>.<projection>.lora_{a,b}`` and writes an
archive the native reader (``src/multistream_imsa.rs``) and the GPU bindings
(``src/gpu/multistream/adapter.rs``) accept unchanged:

- IMSA0001 framing: 8-byte magic, little-endian ``u32`` JSON header length,
  compact JSON header holding the tensor directory, then one flat payload the
  directory's byte offsets address;
- every tensor and header scalar the native parser intentionally allows
  survives byte-exact at its original payload offset;
- the new pair is f16 little endian ``[3, rank, in]`` / ``[3, out, rank]``; the
  trained plane sits at ``pass_index`` (0 physical, 1/2 loop iterations) and
  the other planes are exact +0.0, so untrained passes contribute nothing;
- the header carries the global numeric ``lora_alpha`` and the rank hint, the
  pair is capped at the native rank limit of 64, controller projections bind
  only on the recurrent layers 6..17 at their fixed widths, and a missing or
  zero-byte ``readout`` starts an empty archive.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

MAGIC = b"IMSA0001"
HEADER_PREFIX = 12
CHANNELS = 7
OUTPUTS = 4
LORA_PASSES = 3
MAX_HEAD_RANK = 128

# Physical model geometry, from src/gpu/model.rs and src/traversal.rs.
E = 2304
N_PHYS = 24
LOOP_START = 6
LOOP_END = 18  # recurrent physical layers are 6..=17

# Largest LoRA rank the GPU bindings accept (adapter.rs ``validate_lora``).
MAX_LORA_RANK = 64

DEFAULT_SILENCE_ID = 200_007
DEFAULT_TOOL_ID = 200_049
DEFAULT_PEER_ID = 200_009
DEFAULT_EOM_ID = 200_010
DEFAULT_LORA_RANK = 32
DEFAULT_LORA_ALPHA = 64.0

# LoRA-capable projections per ``BoundAdapter::bind``: the attention/MLP core
# projections bind on every physical layer with model-defined widths, while the
# loop-core controllers exist only on the recurrent layers at fixed widths.
CORE_PROJECTIONS = ("wq", "wk", "wv", "wo", "gate_attn", "wr", "attn_sink_proj")
CTRL_PROJECTIONS = {
    f"{ctrl}.{part}": dims
    for ctrl in ("ctrl_q", "ctrl_k", "ctrl_v", "ctrl_mlp")
    for part, dims in (("down", (2 * E, 64)), ("gain", (64, E)), ("forget", (64, E)))
}


def _int(value, what):
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{what} must be an integer, got {value!r}")
    return value


def _projection_binding(layer, projection):
    """Fixed (in_dim, out_dim) a binding imposes, or None when model-defined.

    Mirrors the LoRA validation in ``adapter.rs``: core projections exist on
    every physical layer with widths taken from the bound weights, while the
    controller projections only exist on the recurrent layers.
    """
    if projection in CORE_PROJECTIONS:
        return None
    dims = CTRL_PROJECTIONS.get(projection)
    if dims is None:
        known = ", ".join((*CORE_PROJECTIONS, *sorted(CTRL_PROJECTIONS)))
        raise ValueError(
            f"unsupported projection {projection!r}; native bindings are {known}"
        )
    if not LOOP_START <= layer < LOOP_END:
        raise ValueError(
            f"projection {projection!r} binds only on recurrent layers "
            f"{LOOP_START}..{LOOP_END - 1}, got layer {layer}"
        )
    return dims


# ----------------------------------------------------------------- native reader


def _scalar_u32(header, key, default):
    if key not in header or header[key] is None:
        return default
    value = header[key]
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not 0 <= value <= 0xFFFF_FFFF
    ):
        raise ValueError(f"imsa: header field {key} must be an unsigned 32-bit integer")
    return value


def _scalar_f32(header, key, default):
    if key not in header or header[key] is None:
        return default
    value = header[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"imsa: header field {key} must be a number")
    value = float(value)
    with np.errstate(over="ignore"):
        narrow = np.float32(value)
    if not math.isfinite(value) or not math.isfinite(narrow):
        raise ValueError(f"imsa: header field {key} must be finite as f32")
    return float(narrow)


def _scalar_bool(header, key, default):
    if key not in header or header[key] is None:
        return default
    if not isinstance(header[key], bool):
        raise ValueError(f"imsa: header field {key} must be a boolean")
    return header[key]


def _scalar_str(header, key, default):
    if key not in header or header[key] is None:
        return default
    if not isinstance(header[key], str):
        raise ValueError(f"imsa: header field {key} must be a string")
    return header[key]


def _tensor_map(header, payload):
    """Directory entries validated like the native ``tensor_map``."""
    entries = header.get("tensors")
    if entries is None:
        return {}
    if not isinstance(entries, list):
        raise ValueError("imsa: header field tensors must be an array")
    tensors = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("imsa: every tensors[] entry must be an object")
        name = entry.get("name")
        if not isinstance(name, str):
            raise ValueError("imsa: tensor entry is missing a string name")
        if not name:
            raise ValueError("imsa: tensor with empty name")
        dtype = entry.get("dtype")
        if dtype == "f32":
            item = 4
        elif dtype == "f16":
            item = 2
        else:
            raise ValueError(f"tensor {name}: unknown dtype {dtype!r}")
        shape = entry.get("shape")
        if not isinstance(shape, list) or any(
            isinstance(d, bool) or not isinstance(d, int) or d < 0 for d in shape
        ):
            raise ValueError(f"tensor {name}: shape must be an array of unsigned integers")
        offset = entry.get("offset")
        if (
            isinstance(offset, bool)
            or not isinstance(offset, int)
            or not 0 <= offset <= 0xFFFF_FFFF
        ):
            raise ValueError(f"tensor {name}: offset {offset!r} must be a u32 byte offset")
        nbytes = entry.get("nbytes")
        if isinstance(nbytes, bool) or not isinstance(nbytes, int) or nbytes < 0:
            raise ValueError(f"tensor {name}: nbytes must be an unsigned integer")
        expected = math.prod(shape) * item
        if nbytes != expected:
            raise ValueError(
                f"tensor {name}: {nbytes} bytes for shape {shape} ({dtype}), "
                f"expected {expected}"
            )
        if nbytes == 0:
            raise ValueError(f"tensor {name}: empty tensor")
        if offset % item:
            raise ValueError(f"tensor {name}: offset {offset} is not {item}-byte aligned")
        if offset + nbytes > len(payload):
            raise ValueError(
                f"tensor {name}: [{offset}, {offset + nbytes}) leaves the "
                f"{len(payload)}-byte payload"
            )
        if name in tensors:
            raise ValueError(f"imsa: duplicate tensor name {name!r}")
        tensors[name] = {
            "shape": list(shape),
            "offset": offset,
            "nbytes": nbytes,
            "dtype": dtype,
        }
    return tensors


def _lora_pairs(tensors):
    """Pair ``*.lora_a``/``*.lora_b`` halves like the native ``lora_pairs``."""
    a_sides = {n[: -len(".lora_a")]: t for n, t in tensors.items() if n.endswith(".lora_a")}
    b_sides = {n[: -len(".lora_b")]: t for n, t in tensors.items() if n.endswith(".lora_b")}
    loras = {}
    for prefix, a in a_sides.items():
        b = b_sides.get(prefix)
        if b is None:
            raise ValueError(f"imsa: {prefix}.lora_a is missing its .lora_b half")
        for side, t in (("lora_a", a), ("lora_b", b)):
            if t["dtype"] != "f16":
                raise ValueError(f"{prefix}.{side} must be f16")
            if len(t["shape"]) != 3:
                raise ValueError(
                    f"{prefix}.{side} must be 3-D [passes, dim, dim], got shape {t['shape']}"
                )
        num_passes, rank, in_dim = a["shape"]
        out_dim = b["shape"][1]
        if b["shape"][2] != rank:
            raise ValueError(
                f"{prefix}: lora_a rank {rank} disagrees with lora_b rank {b['shape'][2]}"
            )
        if b["shape"][0] != num_passes:
            raise ValueError(
                f"{prefix}: lora_a has {num_passes} passes, lora_b has {b['shape'][0]}"
            )
        if num_passes not in (1, LORA_PASSES):
            raise ValueError(
                f"{prefix}.lora_a has {num_passes} passes; only 1 or {LORA_PASSES} are valid"
            )
        loras[prefix] = {
            "a_off": a["offset"],
            "b_off": b["offset"],
            "num_passes": num_passes,
            "rank": rank,
            "in_dim": in_dim,
            "out_dim": out_dim,
        }
    for prefix in b_sides:
        if prefix not in a_sides:
            raise ValueError(f"imsa: {prefix}.lora_b is missing its .lora_a half")
    return loras


def _embedding_dim(t, name, n_channels=CHANNELS):
    if t["dtype"] != "f32":
        raise ValueError(f"tensor {name} must be f32, got {t['dtype']}")
    if len(t["shape"]) != 2 or t["shape"][0] != n_channels:
        raise ValueError(
            f"tensor {name}: expected shape [{n_channels}, dim], got {t['shape']}"
        )
    return t["shape"][1]


def _check_channel_embeddings(tensors, dims, n_channels=CHANNELS):
    for name in ("channel_embedding.weight", "output_channel_embedding.weight"):
        if name in tensors:
            dims.append((name, _embedding_dim(tensors[name], name, n_channels)))


def _check_output_head(tensors, dims):
    w1 = tensors.get("output_channel_head.w1")
    b1 = tensors.get("output_channel_head.b1")
    w2 = tensors.get("output_channel_head.w2")
    if w1 is None and b1 is None and w2 is None:
        return 0
    if w1 is None or b1 is None or w2 is None:
        raise ValueError("imsa: output_channel_head requires w1, b1 and w2 together")
    for part, t in (("w1", w1), ("b1", b1), ("w2", w2)):
        if t["dtype"] != "f32":
            raise ValueError(f"tensor output_channel_head.{part} must be f32, got {t['dtype']}")
    if len(w1["shape"]) != 3 or w1["shape"][0] != OUTPUTS:
        raise ValueError(
            f"tensor output_channel_head.w1: expected shape [{OUTPUTS}, rank, dim], "
            f"got {w1['shape']}"
        )
    rank = w1["shape"][1]
    if rank == 0 or rank > MAX_HEAD_RANK:
        raise ValueError(
            f"tensor output_channel_head.w1: rank {rank} outside 1..={MAX_HEAD_RANK}"
        )
    if b1["shape"] != [OUTPUTS, rank]:
        raise ValueError(
            f"tensor output_channel_head.b1: expected shape [{OUTPUTS}, {rank}], "
            f"got {b1['shape']}"
        )
    if (
        len(w2["shape"]) != 3
        or w2["shape"][0] != OUTPUTS
        or w2["shape"][2] != rank
        or w2["shape"][1] != w1["shape"][2]
    ):
        raise ValueError(
            f"tensor output_channel_head.w2: expected shape [{OUTPUTS}, "
            f"{w1['shape'][2]}, {rank}], got {w2['shape']}"
        )
    dims.append(("output_channel_head.w1", w1["shape"][2]))
    dims.append(("output_channel_head.w2", w2["shape"][1]))
    return rank


def _check_deltas(tensors, dims):
    unembed_len = None
    for kind in ("silence_adapter", "tool_adapter", "peer_adapter"):
        for part in ("embed_delta", "unembed_delta", "unembed_bias"):
            name = f"{kind}.{part}"
            if name not in tensors:
                continue
            t = tensors[name]
            if t["dtype"] != "f32":
                raise ValueError(f"tensor {name} must be f32, got {t['dtype']}")
            if part == "embed_delta":
                if len(t["shape"]) != 1:
                    raise ValueError(
                        f"tensor {name}: expected a 1-D [dim] shape, got {t['shape']}"
                    )
                dims.append((name, t["shape"][0]))
            elif part == "unembed_delta":
                if len(t["shape"]) != 1:
                    raise ValueError(
                        f"tensor {name}: expected a 1-D [vocab] shape, got {t['shape']}"
                    )
                if unembed_len is not None and unembed_len != t["shape"][0]:
                    raise ValueError(
                        f"tensor {name}: unembed_delta length {t['shape'][0]} "
                        f"disagrees with earlier {unembed_len}"
                    )
                unembed_len = t["shape"][0]
            elif math.prod(t["shape"]) != 1:
                raise ValueError(
                    f"tensor {name}: must hold exactly one f32, shape {t['shape']}"
                )


def _is_sconv(name):
    """Short-conv structural weights: ``layers.{i}.{k,v,attn,mlp}_sconv.weight``."""
    if not name.startswith("layers."):
        return False
    rest = name[len("layers.") :]
    if "." not in rest:
        return False
    return rest.split(".", 1)[1] in (
        "k_sconv.weight",
        "v_sconv.weight",
        "attn_sconv.weight",
        "mlp_sconv.weight",
    )


def _check_structural(tensors):
    for name, t in tensors.items():
        if name.endswith(".lora_a") or name.endswith(".lora_b"):
            continue
        sconv = _is_sconv(name)
        query = (
            name.startswith("attn_res_mlp_queries.")
            or name.startswith("attn_res_attn_queries.")
            or name
            in (
                "attn_res_output_query",
                "middle_cycle_cross_pass_queries",
                "middle_cycle_cross_pass_kv_queries",
            )
        )
        if not sconv and not query:
            continue
        if t["dtype"] != "f32":
            raise ValueError(f"tensor {name} must be f32, got {t['dtype']}")
        if sconv and (len(t["shape"]) != 2 or t["shape"][1] != 4):
            raise ValueError(
                f"tensor {name}: short-conv weights must be [dim, 4], got {t['shape']}"
            )


def _check_model_dims(dims):
    if not dims:
        return
    first, width = dims[0]
    for other, other_width in dims:
        if other_width != width:
            raise ValueError(
                f"imsa: model dim disagrees: {first} says {width}, {other} disagrees"
            )


def _no_json_constant(literal):
    raise ValueError(f"imsa: header is not valid JSON: {literal} is not a JSON value")


def parse_adapter(raw):
    """Validate an IMSA0001 archive under the native reader's rules.

    Mirrors ``Adapter::parse`` in ``src/multistream_imsa.rs`` — framing, header
    scalars, tensor directory, LoRA pairing, named-tensor shapes and the
    cross-tensor model-dim agreement — so a sidecar is only accepted when the
    native reader would accept it. Returns the header, the payload the offsets
    address, the tensor directory and the LoRA pair descriptors.
    """
    if len(raw) < HEADER_PREFIX:
        raise ValueError("imsa: file shorter than the 12-byte magic+length prefix")
    if raw[:8] != MAGIC:
        raise ValueError("imsa: bad magic (expected IMSA0001)")
    hlen = int.from_bytes(raw[8:HEADER_PREFIX], "little")
    data_start = HEADER_PREFIX + hlen
    if data_start > len(raw):
        raise ValueError(
            f"imsa: header length {hlen} runs past the {len(raw)}-byte file"
        )
    try:
        header = json.loads(
            raw[HEADER_PREFIX:data_start].decode("utf-8"),
            parse_constant=_no_json_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"imsa: header is not valid JSON: {exc}") from None
    if not isinstance(header, dict):
        raise ValueError("imsa: header must be a JSON object")
    payload = raw[data_start:]
    if len(payload) > 0xFFFF_FFFF:
        raise ValueError(
            f"imsa: payload of {len(payload)} bytes exceeds the u32 offset space"
        )
    silence_id = _scalar_u32(header, "silence_token_id", DEFAULT_SILENCE_ID)
    tool_id = _scalar_u32(header, "tool_token_id", DEFAULT_TOOL_ID)
    peer_id = _scalar_u32(header, "peer_token_id", DEFAULT_PEER_ID)
    eom_id = _scalar_u32(header, "end_message_token_id", DEFAULT_EOM_ID)
    lora_rank = _scalar_u32(header, "lora_rank", DEFAULT_LORA_RANK)
    lora_alpha = _scalar_f32(header, "lora_alpha", DEFAULT_LORA_ALPHA)
    tensors = _tensor_map(header, payload)
    loras = _lora_pairs(tensors)
    dims = []
    n_channels = len(header["channels"]) if isinstance(header.get("channels"), list) else CHANNELS
    out_head_rank = _check_output_head(tensors, dims)
    _check_channel_embeddings(tensors, dims, n_channels)
    _check_deltas(tensors, dims)
    _check_structural(tensors)
    _check_model_dims(dims)
    return {
        "header": header,
        "payload": payload,
        "tensors": tensors,
        "loras": loras,
        "silence_id": silence_id,
        "tool_id": tool_id,
        "peer_id": peer_id,
        "eom_id": eom_id,
        "lora_rank": lora_rank,
        "lora_alpha": lora_alpha,
        "native_framing": _scalar_bool(header, "native_framing", False),
        "preamble": _scalar_str(header, "preamble", ""),
        "has_tool_adapter": _scalar_bool(header, "has_tool_adapter", False)
        or "tool_adapter.unembed_delta" in tensors,
        "has_peer_adapter": _scalar_bool(header, "has_peer_adapter", False)
        or "peer_adapter.unembed_delta" in tensors,
        "out_head_rank": out_head_rank,
    }


def lora_pass(parsed, prefix, pass_index):
    """Pass-adjusted offsets for one pair, mirroring ``Adapter::lora``/``LoraPass``.

    Returns None when the pair is absent or ``pass_index`` is past a multi-pass
    pair's pass count; a single-pass pair folds every pass to pass 0.
    """
    pair = parsed["loras"].get(prefix)
    if pair is None:
        return None
    index = pass_index
    if pair["num_passes"] > 1:
        if index >= pair["num_passes"]:
            return None
    else:
        index = 0
    return {
        "a_off": pair["a_off"] + index * pair["rank"] * pair["in_dim"] * 2,
        "b_off": pair["b_off"] + index * pair["out_dim"] * pair["rank"] * 2,
        "rank": pair["rank"],
        "in_dim": pair["in_dim"],
        "out_dim": pair["out_dim"],
    }


def serialize_adapter(header, payload):
    """Serialise IMSA0001 framing: magic, LE u32 header length, JSON header, payload."""
    blob = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return MAGIC + len(blob).to_bytes(4, "little") + blob + bytes(payload)


# ----------------------------------------------------------------------- export


def _trained(x, what):
    """Validate one 2-D master matrix and round it to f16 storage order."""
    x = np.asarray(x)
    if x.ndim != 2:
        raise ValueError(f"{what} master must be 2-D, got shape {x.shape}")
    if min(x.shape) < 1:
        raise ValueError(f"{what} master has an empty dimension: {x.shape}")
    with np.errstate(over="ignore"):
        wide = x.astype(np.float32, copy=False)
        if not np.all(np.isfinite(wide)):
            raise ValueError(f"{what} holds non-finite values")
        narrow = wide.astype("<f2")
        if not np.all(np.isfinite(narrow)):
            raise ValueError(f"{what} values do not fit f16 without overflow")
    return narrow


def export_imsa(
    readout: Path,
    output: Path,
    *,
    layer: int,
    projection: str,
    pass_index: int,
    a: np.ndarray,
    b: np.ndarray,
    alpha: float,
) -> None:
    """Append one pass-specific LoRA pair to a native multistream adapter.

    ``readout`` is the Work157 readout sidecar to extend; a missing or
    zero-byte file starts an empty archive. ``layer`` is the physical layer
    index (0..23), ``projection`` one of the bound projection names,
    ``pass_index`` the native pass whose plane carries the trained matrices
    (0 on the physical layers, 1/2 on loop iterations), ``a``/``b`` the
    [rank, in] / [out, rank] master matrices, and ``alpha`` the global
    ``lora_alpha`` the native parser reads as f32.

    Existing tensors and header metadata are preserved byte-exact at their
    payload offsets, and the untrained planes are written as exact +0.0.
    Raises ValueError for anything the native reader would reject, TypeError
    for mistyped arguments.
    """
    layer = _int(layer, "layer")
    if not 0 <= layer < N_PHYS:
        raise ValueError(f"layer {layer} is outside the physical layers 0..{N_PHYS - 1}")
    if not isinstance(projection, str):
        raise TypeError(f"projection must be a string, got {projection!r}")
    binding = _projection_binding(layer, projection)
    pass_index = _int(pass_index, "pass_index")
    if not 0 <= pass_index < LORA_PASSES:
        raise ValueError(
            f"pass_index {pass_index} is outside the {LORA_PASSES} native passes"
        )
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
        raise TypeError(f"lora_alpha must be a number, got {alpha!r}")
    try:
        alpha_value = float(alpha)
    except OverflowError:
        raise ValueError(f"lora_alpha {alpha!r} is not finite as f32") from None
    with np.errstate(over="ignore"):
        alpha32 = np.float32(alpha_value)
    if not math.isfinite(alpha_value) or not math.isfinite(alpha32):
        raise ValueError(f"lora_alpha {alpha!r} is not finite as f32")

    a16 = _trained(a, "lora_a")
    b16 = _trained(b, "lora_b")
    rank, in_dim = a16.shape
    out_dim = b16.shape[0]
    if b16.shape[1] != rank:
        raise ValueError(
            f"lora_a rank {rank} disagrees with lora_b rank {b16.shape[1]}"
        )
    if rank > MAX_LORA_RANK:
        raise ValueError(
            f"lora rank {rank} exceeds the native limit of {MAX_LORA_RANK}"
        )
    if binding is not None and (in_dim, out_dim) != binding:
        raise ValueError(
            f"layers.{layer}.{projection}: expected {binding[0]} → {binding[1]}, "
            f"got {in_dim} → {out_dim}"
        )

    try:
        raw = Path(readout).read_bytes()
    except FileNotFoundError:
        raw = b""
    if raw:
        base = parse_adapter(raw)
        header = dict(base["header"])
        payload = bytearray(base["payload"])
        entries = list(header.get("tensors") or [])
    else:
        header = {}
        payload = bytearray()
        entries = []

    a_planes = np.zeros((LORA_PASSES, rank, in_dim), dtype="<f2")
    a_planes[pass_index] = a16
    b_planes = np.zeros((LORA_PASSES, out_dim, rank), dtype="<f2")
    b_planes[pass_index] = b16
    # Pad so the new f16 tensors stay aligned without moving any old offset.
    payload += b"\x00" * (-len(payload) % 4)
    a_off = len(payload)
    payload += a_planes.tobytes()
    b_off = len(payload)
    payload += b_planes.tobytes()

    prefix = f"layers.{layer}.{projection}"
    header["lora_alpha"] = float(alpha32)
    header["lora_rank"] = rank
    header["tensors"] = [
        *entries,
        {
            "name": f"{prefix}.lora_a",
            "dtype": "f16",
            "shape": [LORA_PASSES, rank, in_dim],
            "offset": a_off,
            "nbytes": a_planes.nbytes,
        },
        {
            "name": f"{prefix}.lora_b",
            "dtype": "f16",
            "shape": [LORA_PASSES, out_dim, rank],
            "offset": b_off,
            "nbytes": b_planes.nbytes,
        },
    ]
    blob = serialize_adapter(header, payload)
    parse_adapter(blob)  # never emit an archive the native reader would reject
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(blob)
