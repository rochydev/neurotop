# The README's live-mode GIF, recorded with VHS (https://github.com/charmbracelet/vhs).
#
# From the repository root, with SmolLM2-360M-Instruct already downloaded (run
# `neurotop run --plain --prompt hi` once):
#
#   cargo build --release
#   vhs docs/live.tape
#
# It types a question, watches the model answer on the CPU, then travels back and picks heads.

Output docs/live.gif

Set Shell bash
Set FontSize 12
Set Width 960
Set Height 600
Set Padding 8
Set TypingSpeed 55ms
Set Framerate 10

Hide
# Give the shell time to start. The first key of a session can be lost (seen with VHS on
# Windows), so the line starts with a space, which the shell ignores.
Sleep 2s
# A function, not PATH: on Windows $PWD can start with "C:", whose colon would split PATH.
Type ' neurotop() { ./target/release/neurotop "$@"; }; export COLORTERM=truecolor; clear'
Enter
Sleep 500ms
Show

Type "neurotop run --max-tokens 48"
Sleep 300ms
Enter
Sleep 1200ms

# The prompt box opens while the model loads.
Type "Why is the sky blue?"
Sleep 600ms
Enter

# The answer streams in, token by token.
Sleep 3500ms

# Travel back: every panel shows that moment.
Left@250ms 8
Sleep 1s

# Pick heads: the tokens each one reads light up in the text.
Tab
Sleep 1.2s
Tab
Sleep 1.5s

Type "q"
Sleep 500ms
