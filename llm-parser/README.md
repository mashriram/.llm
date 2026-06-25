LLM Parser - .llm format and conversion tools

This crate provides a memory-mapped `.llm` reader/writer and conversion utilities
to import GGUF and SafeTensors files into the aligned, lossless `.llm` container.

Quick CLI usage (built from crate):

```
cargo run --bin llm_convert -- <src_model> <dest.llm> --compress
```

Example:

```
cargo run --bin llm_convert -- models/gemma.gguf models/gemma.llm
```

.llm specification (summary):
- 0..4: magic `LLM\0`
- version (u32)
- metadata_len (u64)
- tensor_index_len (u64)
- metadata JSON (UTF-8)
- padding to 64-byte boundary
- tensor index JSON (array of tensor metadata)
- padding to 64-byte boundary
- tensor data blocks (each 64-byte aligned)

The writer attempts to preserve quant markers found in source formats (GGUF 4-bit/8-bit markers). Per-block scale extraction for complex GGUF K-quants is a follow-up step.

See tests in `tests/` for example conversions.
