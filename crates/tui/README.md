# neurotop-tui

The terminal UI of [neurotop](https://github.com/RochyDev/neurotop), an "htop for the neurons
of an LLM", built on ratatui.

It depends only on `neurotop-trace`, never on the inference engine, so the UI is developed and
tested by replaying recorded traces. The design is Elm-like (`App` → `Action` → `update` →
`view`); live sessions receive frames over a channel from an inference thread run by the
`neurotop` binary.

License: MIT OR Apache-2.0.
