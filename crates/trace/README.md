# neurotop-trace

The data model and file format of [neurotop](https://github.com/RochyDev/neurotop), an
"htop for the neurons of an LLM".

A `Trace` is one generation session: metadata (model, prompt, sampling settings) plus one
`TokenFrame` per generated token, holding the candidates, entropy, and a per-layer summary of
the residual stream, MLP activations, attention heads, and logit lens.

`.ntrace` files are versioned (`NTRACE` magic, a `u16` format version, then a postcard
payload). Older versions are read and migrated; `neurotop export` turns any of them into JSON.

This crate has no heavy dependencies, so other tools can read neurotop traces.

License: MIT OR Apache-2.0.
