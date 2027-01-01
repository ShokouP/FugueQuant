# SPDX-License-Identifier: Apache-2.0
"""Create a private FQ-enabled GGML copy. Never edit an upstream checkout."""

from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
SDK = HERE.parents[1]
REVISION = "f1abd29bce8675f9c57a8d970e8a520b37f87b2a"
TYPES = ((16, 144, 256, 258), (32, 145, 256, 130), (64, 146, 1024, 258), (128, 147, 128, 18))

# Pin every edited file and the GGML/CPU build entry points. Normalize CRLF.
PINS = {
    "include/ggml.h": "08e576b8622d7b44f1c790ff0b64caa986c557e977c350a9e9df999ecd1ac159",
    "src/ggml.c": "78715d37fce007cef2e0a031ea2341e9488da13be3e91334907e50e720efaa6e",
    "src/ggml-quants.c": "dcaf2b907467d7a156b6bd4404cfff2a81a7ad1b59ce00cead1aaa7673a6715d",
    "src/gguf.cpp": "9f6d50f5815670760de66b5cdb21451b46eec6febee15abc7a99c871e2900273",
    "src/ggml-cpu/ggml-cpu.c": "20ea4038bc80ff3b698d6edb15fa925b1360a75b79fcbd0f875762fe0503f5b5",
    "src/ggml-cpu/ggml-cpu.cpp": "1c014abae3d5c968acce9acc45c97038f64731db1b4a3a2217edf078d7df395e",
    "src/ggml-cpu/ops.cpp": "f079c68eadf827e48477024fa7dd730606349a35f6db6bd0a3736b81b3f85ca7",
    "src/CMakeLists.txt": "119132e0d3e7ef1e8c47613cfb85f967911f4efced3daa5e27f67b7681bc9f75",
    "CMakeLists.txt": "481b522c11916bd53b81217098c441e44319e2ae3ecd5212df1d1412a348176e",
    "src/ggml-cpu/CMakeLists.txt": "b7890f7da9d88b4fecd9257b6e2157266551e0b5c9375edf7a10d6c84c57ede7",
}


def edits(src: Path):
    text = {}
    for name, digest in PINS.items():
        raw = (src / name).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"{name} differs from pinned llama.cpp {REVISION}")
        text[name] = raw.decode("utf-8")

    changed = set()

    def replace(name, before, after):
        if text[name].count(before) != 1:
            raise ValueError(f"expected a unique patch site in {name}")
        text[name] = text[name].replace(before, after)
        changed.add(name)

    replace(
        "include/ggml.h",
        "        GGML_TYPE_COUNT   = 144,",
        "".join(f"        GGML_TYPE_FQ{d} = {code},\n" for d, code, _, _ in TYPES)
        + "        GGML_TYPE_COUNT   = 148,",
    )
    traits = "static const struct ggml_type_traits type_traits[GGML_TYPE_COUNT] = {\n"
    replace(
        "src/ggml.c",
        traits,
        '#include "fq/fq-ggml.h"\n'
        + traits
        + "".join(
            f'    [GGML_TYPE_FQ{d}] = {{ .type_name = "fq{d}", .blck_size = {block}, '
            f".type_size = {width}, .is_quantized = true, .to_float = fq_to_float_{d} }},\n"
            for d, _, block, width in TYPES
        ),
    )
    cpu = "static const struct ggml_type_traits_cpu type_traits_cpu[GGML_TYPE_COUNT] = {\n"
    replace(
        "src/ggml-cpu/ggml-cpu.c",
        cpu,
        '#include "../fq/fq-ggml.h"\n'
        + cpu
        + "".join(
            f"    [GGML_TYPE_FQ{d}] = {{ .vec_dot = fq_dot_{d}, "
            ".vec_dot_type = GGML_TYPE_F32, .nrows = 1 },\n"
            for d, *_ in TYPES
        ),
    )
    valid = "bool ggml_validate_row_data(enum ggml_type type, const void * data, size_t nbytes) {\n"
    replace(
        "src/ggml-quants.c",
        valid,
        '#include "fq/fq-ggml.h"\n'
        + valid
        + "".join(
            f"    if (type == GGML_TYPE_FQ{d}) return fq_ggml_valid({d}, data, nbytes);\n"
            for d, *_ in TYPES
        ),
    )
    # Existing get_rows_q uses the registered to_float callback.
    get = "                ggml_compute_forward_get_rows_q(params, dst);"
    match = "        case GGML_TYPE_IQ2_S:\n            {\n" + get
    replace(
        "src/ggml-cpu/ops.cpp",
        match,
        "".join(f"        case GGML_TYPE_FQ{d}:\n" for d, *_ in TYPES) + match,
    )
    # The clamp switch is exhaustive. Explicitly reject writes to private weights.
    reject = "        case GGML_TYPE_COUNT:\n"
    replace(
        "src/ggml-cpu/ops.cpp",
        reject,
        "".join(f"        case GGML_TYPE_FQ{d}:\n" for d, *_ in TYPES) + reject,
    )
    # Prevent advertising unsupported weight-writing or non-F32 operations.
    cpu_check = "    // check extra buffer types\n"
    replace(
        "src/ggml-cpu/ggml-cpu.cpp",
        cpu_check,
        """    const auto is_fq = [](const ggml_tensor * t) {
        return t && t->type >= GGML_TYPE_FQ16 && t->type <= GGML_TYPE_FQ128;
    };
    if (is_fq(op) || is_fq(src1)) return false;
    if (is_fq(src0)) {
        if (!src1 || op->type != GGML_TYPE_F32 || !ggml_is_contiguous(src0)) return false;
        if (op->op == GGML_OP_GET_ROWS) return src1->type == GGML_TYPE_I32;
        return (op->op == GGML_OP_MUL_MAT || op->op == GGML_OP_MUL_MAT_ID) &&
               src1->type == GGML_TYPE_F32 && ggml_is_contiguous(src1);
    }

"""
        + cpu_check,
    )
    hook = "            info.t.type = ggml_type(type);\n"
    replace(
        "src/gguf.cpp",
        hook,
        """            if (type >= GGML_TYPE_FQ16 && type <= GGML_TYPE_FQ128) {
                const int64_t abi = gguf_find_key(ctx, "fuguequant.abi");
                const int64_t fmt = gguf_find_key(ctx, "fuguequant.format");
                if (abi < 0 || gguf_get_kv_type(ctx, abi) != GGUF_TYPE_UINT32 ||
                    gguf_get_val_u32(ctx, abi) != 1 ||
                    fmt < 0 || gguf_get_kv_type(ctx, fmt) != GGUF_TYPE_STRING ||
                    ctx->kv[fmt].get_val<std::string>() != "fq-packet-v1") {
                    GGML_LOG_ERROR("FQ: missing or unsupported private GGUF markers\\n");
                    ok = false;
                    break;
                }
            }
"""
        + hook,
    )
    cmake = "set_target_properties(ggml-base PROPERTIES\n"
    replace(
        "src/CMakeLists.txt",
        cmake,
        """if (NOT GGML_PRIVATE_FQ OR BUILD_SHARED_LIBS OR GGML_BACKEND_DL)
    message(FATAL_ERROR "Use GGML_PRIVATE_FQ=ON with a static CPU build")
endif()
target_sources(ggml-base PRIVATE fq/fuguequant.cpp)
if (MSVC)
    set_property(SOURCE fq/fuguequant.cpp APPEND PROPERTY COMPILE_OPTIONS /fp:strict)
else()
    set_property(SOURCE fq/fuguequant.cpp APPEND PROPERTY COMPILE_OPTIONS -fno-fast-math -ffp-contract=off)
endif()

"""
        + cmake,
    )
    return {name: text[name] for name in sorted(changed)}


def prepare(source: Path, dest: Path):
    source = source.resolve(strict=True)
    if dest.exists() or dest.is_symlink() or dest.resolve().is_relative_to(source):
        raise ValueError("use a fresh output directory outside the supplied source tree")
    src = source / "ggml"
    updates = edits(src)
    dest.mkdir(parents=True)
    shutil.copytree(
        src, dest / "ggml", ignore=shutil.ignore_patterns(".git", "build", "__pycache__")
    )
    for name, content in updates.items():
        path = dest / "ggml" / name
        path.write_bytes(content.encode("utf-8"))
    extension = dest / "ggml" / "src" / "fq"
    extension.mkdir()
    shutil.copyfile(HERE / "fq-ggml.h", extension / "fq-ggml.h")
    for name in ("fuguequant.h", "fuguequant.cpp", "codebooks.inc"):
        shutil.copyfile(SDK / "native" / name, extension / name)
    for name in ("LICENSE", "NOTICE"):
        shutil.copyfile(SDK / name, extension / name)
    shutil.copyfile(source / "LICENSE", dest / "LICENSE")
    print(f"Prepared {len(updates)} edits to a GGML copy from {REVISION} at {dest}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="trusted local llama.cpp source root")
    parser.add_argument("output", type=Path, help="new folder outside the source tree")
    parser.add_argument("--enable-private-fq", action="store_true", required=True)
    args = parser.parse_args()
    try:
        prepare(args.source, args.output)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
