"""Single source of truth for output and recipe file names.

Rules:
  * quant output  = display name + short format tag   (My-Model-int8-convrot)
  * derived output = input name + short operation tag (My-Lora-norm)
  * the tag uses the separator the name already uses ("-" or "_")
  * a trailing full-precision tag (BF16/FP16/...) is replaced by the quant tag
  * the recipe shares the output's stem               (My-Model-int8-convrot.txt)

internal/app/output_naming.go mirrors quant_stem/recipe_path; both are checked
against tests/fixtures/output_naming.json.
"""
import os
import re

FORMAT_TAGS = {
    "FP8": "fp8",
    "NVFP4": "nvfp4",
    "NVFP4 HQ": "nvfp4-hq",
    "MXFP8": "mxfp8",
    "Hybrid MXFP8": "hybrid-mxfp8",
    "INT8 Tensor-wise": "int8",
    "INT8 Row-wise ConvRot": "int8",  # legacy alias of the tensor-wise path
    "INT8 Row-wise ConvRot Runtime": "int8-convrot",
    "INT4 ConvRot": "int4-convrot",
    "W4A8": "w4a8",
    "W6A8": "w6a8",
}

_SOURCE_PRECISION = re.compile(r"[-_. ](?:bf16|fp16|fp32|f16|f32)$", re.IGNORECASE)


def _separator(name):
    return "_" if name.count("_") > name.count("-") else "-"


def append_tag(name, tag):
    """Append ``tag`` in the name's own separator style, never twice."""
    sep = _separator(os.path.basename(name))
    tag = tag.replace("-", sep)
    if re.search(rf"[-_. ]{re.escape(tag)}$", name, re.IGNORECASE):
        return name
    return f"{name}{sep}{tag}"


def quant_stem(name, tag):
    """Output stem of a quantized model: source precision out, format tag in."""
    return append_tag(_SOURCE_PRECISION.sub("", name), tag)


def derived_name(source, tag):
    """Default output name: the primary input's own name plus an operation tag."""
    return append_tag(os.path.splitext(os.path.basename(str(source)))[0], tag) + ".safetensors"


def recipe_path(output_path):
    """Recipe sidecar: same stem as the output, ``.txt`` extension."""
    return os.path.splitext(output_path)[0] + ".txt"
