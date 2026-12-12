# The README's demo GIF, recorded with VHS (https://github.com/charmbracelet/vhs).
#
# From the repository root:
#
#   cargo build --release
#   vhs docs/demo.tape
#
# It plays the bundled demo trace, so no model is downloaded. About 17 seconds, under 5 MB.
#
# Size: while tokens stream, almost every frame redraws the whole dashboard, so the GIF grows
# with the canvas and with the seconds of streaming. GitHub shows READMEs about 880 px wide, so
# a larger canvas would only be scaled down.

Output docs/demo.gif

Set Shell bash
Set FontSize 12
Set Width 960
Set Height 600
Set Padding 8
Set TypingSpeed 60ms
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

Type "neurotop demo"
Sleep 400ms
Enter

# Tokens stream in; the heatmap, the lens and attention follow each one.
Sleep 3500ms

# Travel back in time: every panel shows that moment.
Left@300ms 6
Sleep 1.2s

# Pick attention heads: the tokens each one reads light up in the text.
Tab
Sleep 1.2s
Tab
Sleep 1.2s
Tab
Sleep 1.5s

# The selected layer's strongest neurons.
Enter
Sleep 2s
Escape
Sleep 500ms

# Another colormap.
Type "c"
Sleep 2s

Type "q"
Sleep 500ms
