//! Tokenizer wrapper, chat templates and UTF-8-safe incremental decoding.

use std::path::Path;

use crate::EngineError;

/// Turns token ids back into text.
pub trait Decode {
    /// Decodes a whole sequence of ids (special tokens are skipped).
    fn decode(&self, ids: &[u32]) -> Result<String, EngineError>;
}

/// A Hugging Face `tokenizer.json` tokenizer.
pub struct TextTokenizer(tokenizers::Tokenizer);

impl TextTokenizer {
    /// Loads `tokenizer.json`.
    pub fn from_file(path: &Path) -> Result<Self, EngineError> {
        tokenizers::Tokenizer::from_file(path)
            .map(Self)
            .map_err(tokenizer_error)
    }

    /// Parses a `tokenizer.json` document held in memory.
    pub fn from_json(json: &str) -> Result<Self, EngineError> {
        json.parse::<tokenizers::Tokenizer>()
            .map(Self)
            .map_err(tokenizer_error)
    }

    /// Encodes `text`. With `add_special_tokens`, the tokenizer's own post-processor runs
    /// (e.g. it prepends BOS for Llama tokenizers); chat templates already contain those.
    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>, EngineError> {
        let encoding = self
            .0
            .encode(text, add_special_tokens)
            .map_err(tokenizer_error)?;
        Ok(encoding.get_ids().to_vec())
    }

    /// The text of a single token, special tokens included (for showing candidates).
    pub fn token_text(&self, id: u32) -> String {
        self.0
            .decode(&[id], false)
            .unwrap_or_else(|_| format!("<{id}>"))
    }

    /// The text `id` adds after token `prev` (special tokens included). Decoding `id` on its own
    /// would lose a SentencePiece leading space; a token that is only part of a UTF-8 character
    /// has no text of its own and falls back to its standalone decode (`U+FFFD`).
    pub fn token_text_after(&self, prev: u32, id: u32) -> String {
        let decode = |ids: &[u32]| self.0.decode(ids, false).ok();
        let context = decode(&[prev]).filter(|text| !text.ends_with('\u{FFFD}'));
        context
            .zip(decode(&[prev, id]))
            .and_then(|(context, both)| both.strip_prefix(&context).map(str::to_owned))
            .filter(|text| !text.is_empty() && !text.contains('\u{FFFD}'))
            .unwrap_or_else(|| self.token_text(id))
    }

    /// Per-token texts of a sequence, decoded the way generated text is streamed: special
    /// tokens verbatim, and a character split across tokens appears whole on its last token
    /// (earlier ones get `""`). Concatenated, they reproduce the decoded sequence.
    pub fn stream_texts(&self, ids: &[u32]) -> Result<Vec<String>, EngineError> {
        let verbatim = Verbatim(self);
        let mut stream = TextStream::default();
        ids.iter().map(|&id| stream.push(&verbatim, id)).collect()
    }

    /// The id of an exact token string such as `<|im_end|>`, if the vocabulary has it.
    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.0.token_to_id(token)
    }
}

/// Decodes with special tokens kept, for showing prompt tokens.
struct Verbatim<'a>(&'a TextTokenizer);

impl Decode for Verbatim<'_> {
    fn decode(&self, ids: &[u32]) -> Result<String, EngineError> {
        self.0.0.decode(ids, false).map_err(tokenizer_error)
    }
}

impl Decode for TextTokenizer {
    fn decode(&self, ids: &[u32]) -> Result<String, EngineError> {
        self.0.decode(ids, true).map_err(tokenizer_error)
    }
}

impl std::fmt::Debug for TextTokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TextTokenizer")
            .field("vocab_size", &self.0.get_vocab_size(true))
            .finish()
    }
}

#[expect(
    clippy::needless_pass_by_value,
    reason = "used as `map_err(tokenizer_error)`, which hands over the boxed error by value"
)]
fn tokenizer_error(err: tokenizers::Error) -> EngineError {
    EngineError::Tokenizer(err.to_string())
}

/// How a user prompt is wrapped before tokenization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatTemplate {
    /// `<|im_start|>` / `<|im_end|>` turns (SmolLM2 and other ChatML models).
    ChatMl,
    /// Llama 3 header turns.
    Llama3,
    /// No template: the prompt is continued as plain text.
    Raw,
}

impl ChatTemplate {
    /// Picks the template from the special tokens the tokenizer knows.
    pub fn detect(tokenizer: &TextTokenizer) -> Self {
        if tokenizer.token_id("<|im_start|>").is_some() {
            Self::ChatMl
        } else if tokenizer.token_id("<|start_header_id|>").is_some() {
            Self::Llama3
        } else {
            Self::Raw
        }
    }

    /// Wraps a single user message so that the model answers it.
    pub fn apply(self, user: &str) -> String {
        match self {
            Self::ChatMl => {
                format!("<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n")
            }
            Self::Llama3 => format!(
                "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{user}<|eot_id|>\
                 <|start_header_id|>assistant<|end_header_id|>\n\n"
            ),
            Self::Raw => user.to_owned(),
        }
    }

    /// End-of-turn tokens that stop generation, on top of the config's EOS ids.
    pub fn extra_stop_tokens(self) -> &'static [&'static str] {
        match self {
            Self::ChatMl => &["<|im_end|>"],
            Self::Llama3 => &["<|eot_id|>"],
            Self::Raw => &[],
        }
    }
}

/// Incremental detokenizer that never emits half a UTF-8 character.
///
/// Byte-level BPE can split one character across several tokens; until the bytes complete,
/// decoding ends in U+FFFD and [`TextStream::push`] returns `""`, carrying the bytes over.
#[derive(Debug, Default, Clone)]
pub struct TextStream {
    ids: Vec<u32>,
    emitted: usize,
}

impl TextStream {
    /// Starts a stream after `context` (normally the last prompt token), which is decoded but
    /// never emitted. SentencePiece decoders drop the leading space of the first token they
    /// decode; with context, the first generated token is no longer first and keeps its space.
    pub fn with_context(decoder: &impl Decode, context: &[u32]) -> Result<Self, EngineError> {
        let text = decoder.decode(context)?;
        if text.ends_with('\u{FFFD}') {
            // An incomplete character would misalign every later suffix; go without context.
            return Ok(Self::default());
        }
        Ok(Self {
            ids: context.to_vec(),
            emitted: text.len(),
        })
    }

    /// Adds a token and returns the newly completed text (possibly empty).
    pub fn push(&mut self, decoder: &impl Decode, id: u32) -> Result<String, EngineError> {
        self.ids.push(id);
        let text = decoder.decode(&self.ids)?;
        if text.ends_with('\u{FFFD}') {
            return Ok(String::new());
        }
        // Decoding a longer sequence may rewrite earlier characters (e.g. whitespace clean-up);
        // if the emitted prefix no longer lines up on a char boundary, wait for the next token.
        let Some(new) = text.get(self.emitted..) else {
            return Ok(String::new());
        };
        let new = new.to_owned();
        self.emitted = text.len();
        Ok(new)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    /// Decodes ids as raw byte sequences, lossily, like a byte-level BPE tokenizer would.
    struct FakeDecoder(HashMap<u32, Vec<u8>>);

    impl FakeDecoder {
        fn new(pieces: &[(u32, &[u8])]) -> Self {
            Self(
                pieces
                    .iter()
                    .map(|(id, bytes)| (*id, bytes.to_vec()))
                    .collect(),
            )
        }
    }

    impl Decode for FakeDecoder {
        fn decode(&self, ids: &[u32]) -> Result<String, EngineError> {
            let bytes: Vec<u8> = ids.iter().flat_map(|id| self.0[id].clone()).collect();
            Ok(String::from_utf8_lossy(&bytes).into_owned())
        }
    }

    /// Mimics SentencePiece decoders (Metaspace, TinyLlama's `Strip`): the first decoded
    /// token loses its leading space.
    struct SentencePieceDecoder(HashMap<u32, &'static str>);

    impl Decode for SentencePieceDecoder {
        fn decode(&self, ids: &[u32]) -> Result<String, EngineError> {
            let text: String = ids.iter().map(|id| self.0[id]).collect();
            Ok(text.strip_prefix(' ').unwrap_or(&text).to_owned())
        }
    }

    #[test]
    fn context_keeps_the_leading_space_of_the_first_generated_token() {
        let decoder = SentencePieceDecoder(HashMap::from([(1, " is"), (2, " Paris"), (3, ".")]));
        let mut stream = TextStream::with_context(&decoder, &[1]).unwrap();
        assert_eq!(stream.push(&decoder, 2).unwrap(), " Paris");
        assert_eq!(stream.push(&decoder, 3).unwrap(), ".");
    }

    #[test]
    fn context_ending_mid_character_is_ignored() {
        // The prompt ends in the first byte of "é"; that byte must not swallow generated text.
        let decoder = FakeDecoder::new(&[(1, &[0xC3]), (2, b"ok")]);
        let mut stream = TextStream::with_context(&decoder, &[1]).unwrap();
        assert_eq!(stream.push(&decoder, 2).unwrap(), "ok");
    }

    fn tokenizer(vocab: &str, pre_tokenizer: &str, decoder: &str) -> TextTokenizer {
        TextTokenizer::from_json(&format!(
            r#"{{"version":"1.0","truncation":null,"padding":null,
                "added_tokens":[{{"id":9,"content":"<s>","single_word":false,"lstrip":false,
                  "rstrip":false,"normalized":false,"special":true}}],
                "normalizer":null,"pre_tokenizer":{pre_tokenizer},"post_processor":null,
                "decoder":{decoder},
                "model":{{"type":"WordLevel","vocab":{{{vocab},"<s>":9}},"unk_token":"<s>"}}}}"#
        ))
        .unwrap()
    }

    /// SentencePiece-style: `▁` marks a leading space that a standalone decode drops.
    fn sentencepiece() -> TextTokenizer {
        tokenizer(
            r#""▁is":0,"▁Paris":1"#,
            r#"{"type":"Metaspace","replacement":"▁","prepend_scheme":"always","split":true}"#,
            r#"{"type":"Metaspace","replacement":"▁","prepend_scheme":"always","split":true}"#,
        )
    }

    /// Byte-level: "ñ" is the two byte tokens `Ã` (0xC3) and `±` (0xB1).
    fn byte_level() -> TextTokenizer {
        tokenizer(
            r#""a":0,"Ã":1,"±":2"#,
            "null",
            r#"{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}"#,
        )
    }

    #[test]
    fn token_text_after_keeps_the_leading_space() {
        let tok = sentencepiece();
        assert_eq!(tok.token_text(1), "Paris");
        assert_eq!(tok.token_text_after(0, 1), " Paris");
    }

    #[test]
    fn token_text_after_falls_back_for_byte_pieces() {
        let tok = byte_level();
        assert_eq!(tok.token_text_after(0, 0), "a");
        // Half a character has no text of its own; it shows as the replacement character.
        assert_eq!(tok.token_text_after(0, 1), "\u{FFFD}");
    }

    #[test]
    fn stream_texts_complete_split_characters_and_keep_special_tokens() {
        let tok = byte_level();
        assert_eq!(
            tok.stream_texts(&[9, 0, 1, 2, 0]).unwrap(),
            ["<s>", "a", "", "ñ", "a"]
        );
        let sp = sentencepiece();
        assert_eq!(sp.stream_texts(&[0, 1]).unwrap(), ["is", " Paris"]);
    }

    fn stream_all(decoder: &FakeDecoder, ids: &[u32]) -> Vec<String> {
        let mut stream = TextStream::default();
        ids.iter()
            .map(|&id| stream.push(decoder, id).unwrap())
            .collect()
    }

    #[test]
    fn stream_emits_ascii_per_token() {
        let decoder = FakeDecoder::new(&[(1, b"Hel"), (2, b"lo")]);
        assert_eq!(stream_all(&decoder, &[1, 2]), ["Hel", "lo"]);
    }

    #[test]
    fn stream_holds_partial_utf8() {
        let decoder = FakeDecoder::new(&[(1, b"a"), (2, &[0xC3]), (3, &[0xB1]), (4, b"o")]);
        assert_eq!(stream_all(&decoder, &[1, 2, 3, 4]), ["a", "", "ñ", "o"]);
    }

    #[test]
    fn stream_handles_four_byte_emoji() {
        let emoji = "🙂".as_bytes();
        let decoder = FakeDecoder::new(&[
            (1, &emoji[0..1]),
            (2, &emoji[1..2]),
            (3, &emoji[2..3]),
            (4, &emoji[3..4]),
        ]);
        assert_eq!(stream_all(&decoder, &[1, 2, 3, 4]), ["", "", "", "🙂"]);
    }

    #[test]
    fn stream_concatenation_equals_full_decode() {
        let decoder =
            FakeDecoder::new(&[(1, b"\xC2"), (2, b"\xBFQu"), (3, b"\xC3\xA9"), (4, b"?")]);
        let streamed: String = stream_all(&decoder, &[1, 2, 3, 4]).concat();
        assert_eq!(streamed, decoder.decode(&[1, 2, 3, 4]).unwrap());
        assert_eq!(streamed, "¿Qué?");
    }

    #[test]
    fn chatml_template_wraps_prompt() {
        assert_eq!(
            ChatTemplate::ChatMl.apply("hi"),
            "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
        );
        assert_eq!(ChatTemplate::ChatMl.extra_stop_tokens(), ["<|im_end|>"]);
    }

    #[test]
    fn llama3_template_wraps_prompt() {
        assert_eq!(
            ChatTemplate::Llama3.apply("hi"),
            "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nhi<|eot_id|>\
             <|start_header_id|>assistant<|end_header_id|>\n\n"
        );
        assert_eq!(ChatTemplate::Llama3.extra_stop_tokens(), ["<|eot_id|>"]);
    }

    #[test]
    fn raw_template_is_identity() {
        assert_eq!(
            ChatTemplate::Raw.apply("The capital of France is"),
            "The capital of France is"
        );
        assert_eq!(ChatTemplate::Raw.extra_stop_tokens(), &[] as &[&str]);
    }

    #[test]
    #[ignore = "downloads SmolLM2-135M-Instruct from the Hugging Face Hub"]
    fn smollm2_tokenizer_detects_chatml_and_streams_utf8() {
        let files = crate::resolve("HuggingFaceTB/SmolLM2-135M-Instruct").unwrap();
        let tokenizer = TextTokenizer::from_file(&files.tokenizer).unwrap();
        assert_eq!(ChatTemplate::detect(&tokenizer), ChatTemplate::ChatMl);
        assert!(tokenizer.token_id("<|im_end|>").is_some());

        let text = "¿Qué tal? Ñandú 🙂 東京";
        let ids = tokenizer.encode(text, false).unwrap();
        let mut stream = TextStream::default();
        let mut streamed = String::new();
        for id in ids {
            let piece = stream.push(&tokenizer, id).unwrap();
            assert!(
                !piece.contains('\u{FFFD}'),
                "emitted a replacement char: {piece:?}"
            );
            streamed.push_str(&piece);
        }
        assert_eq!(streamed, text);
    }
}
