//! Tokenizer glue for the live loop: encoding text to read, wrapping a user
//! prompt for generation, and streaming detokenization.

use std::collections::HashSet;
use std::path::Path;

use anyhow::anyhow;
use tokenizers::Tokenizer;

pub struct TextCodec {
    tok: Tokenizer,
    /// The same tokenizer with special-token matching off, for message text.
    data: Tokenizer,
    chat: ChatFormat,
    /// Added tokens (`<|im_start|>`, `<think>`, …): template markup rather
    /// than text, which the viewer shows muted.
    markers: HashSet<u32>,
}

/// How a prompt is wrapped for generation. HF chat templates are Jinja; rather
/// than evaluate them, recognise the ChatML family (Qwen) from its special
/// tokens and fall back to the raw prompt otherwise.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChatFormat {
    /// `<|im_start|>user …<|im_end|>` turns. `no_think`: the checkpoint has
    /// `<think>` tokens (Qwen3), so open the reply with an empty think block,
    /// as its template does with `enable_thinking=False`.
    ChatMl {
        no_think: bool,
    },
    /// Qwen4's encoder (`encoding_qwen4.py`): a system turn setting the
    /// reasoning effort, scaffolding and message text tokenized separately
    /// (the text with control tokens unrecognised), and the reply opened with
    /// `<think>` (closed at once when thinking is off).
    Qwen4,
    Plain,
}

impl TextCodec {
    /// `tokenizer.json`, or Qwen4's `tokenizer-compat/tokenizer.json` (its
    /// tokenizer proper is tiktoken's; this file gives the same ids).
    pub fn load(model_dir: &Path) -> anyhow::Result<Self> {
        let (path, qwen4) = match model_dir.join("tokenizer.json") {
            p if p.exists() => (p, false),
            _ => (model_dir.join("tokenizer-compat/tokenizer.json"), true),
        };
        let bytes = std::fs::read(&path).map_err(|e| anyhow!("loading {}: {e}", path.display()))?;
        let mut c = Self::from_bytes(&bytes).map_err(|e| anyhow!("loading {}: {e:#}", path.display()))?;
        if qwen4 {
            c.chat = ChatFormat::Qwen4;
        }
        Ok(c)
    }

    /// From the bytes of a `tokenizer.json`.
    pub fn from_bytes(json: &[u8]) -> anyhow::Result<Self> {
        let tok = Tokenizer::from_bytes(json).map_err(|e| anyhow!("{e}"))?;
        let chat = if tok.token_to_id("<|im_start|>").is_some() {
            ChatFormat::ChatMl {
                no_think: tok.token_to_id("<think>").is_some(),
            }
        } else {
            ChatFormat::Plain
        };
        let markers = tok.get_added_tokens_decoder().keys().copied().collect();
        let mut data = tok.clone();
        data.set_encode_special_tokens(true);
        Ok(Self {
            tok,
            data,
            chat,
            markers,
        })
    }

    /// Qwen4's prompt format, for a codec built from bytes (tests, browser).
    pub fn with_qwen4_chat(mut self) -> Self {
        self.chat = ChatFormat::Qwen4;
        self
    }

    /// Whether prompts can turn the model's thinking on and off.
    pub fn has_thinking(&self) -> bool {
        matches!(
            self.chat,
            ChatFormat::ChatMl { no_think: true } | ChatFormat::Qwen4
        )
    }

    /// Token ids of `text` as written (no BOS/EOS added).
    pub fn encode(&self, text: &str) -> anyhow::Result<Vec<u32>> {
        let enc = self
            .tok
            .encode(text, false)
            .map_err(|e| anyhow!("tokenizing: {e}"))?;
        Ok(enc.get_ids().to_vec())
    }

    /// Token ids of a single-turn chat prompt ending where the reply starts,
    /// with the model's thinking on or off (where it has a switch; see
    /// [`Self::has_thinking`]).
    pub fn chat_prompt(&self, user: &str, thinking: bool) -> anyhow::Result<Vec<u32>> {
        match self.chat {
            ChatFormat::ChatMl { no_think } => {
                // Qwen3's template: an empty think block turns thinking off;
                // with it on, the model opens its own.
                let think = if no_think && !thinking {
                    "<think>\n\n</think>\n\n"
                } else {
                    ""
                };
                self.encode(&format!(
                    "<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n{think}"
                ))
            }
            ChatFormat::Qwen4 => {
                let effort = if thinking { "high" } else { "off" };
                let mut ids = Vec::new();
                for (text, special) in [
                    ("<|im_start|>system\n", true),
                    (&*format!("Reasoning effort is set to {effort}."), false),
                    ("<|im_end|>\n", true),
                    ("<|im_start|>user\n", true),
                    (user, false),
                    ("<|im_end|>\n", true),
                    ("<|im_start|>assistant\n", true),
                    (if thinking { "<think>" } else { "<think></think>" }, true),
                ] {
                    if text.is_empty() {
                        continue;
                    }
                    let tok = if special { &self.tok } else { &self.data };
                    let enc = tok.encode(text, false).map_err(|e| anyhow!("tokenizing: {e}"))?;
                    ids.extend_from_slice(enc.get_ids());
                }
                Ok(ids)
            }
            ChatFormat::Plain => self.encode(user),
        }
    }

    /// Ids that end a generated reply: the config's EOS ids plus ChatML's end-of-turn.
    pub fn stop_ids(&self, eos: &[u32]) -> Vec<u32> {
        let mut ids = eos.to_vec();
        ids.extend(
            ["<|im_end|>", "<|endoftext|>"]
                .iter()
                .filter_map(|t| self.tok.token_to_id(t)),
        );
        ids.sort_unstable();
        ids.dedup();
        ids
    }

    /// Whether `id` is an added token: template markup rather than text.
    pub fn is_marker(&self, id: u32) -> bool {
        self.markers.contains(&id)
    }

    /// One token's text on its own (byte-level pieces of a multi-byte
    /// character show as U+FFFD).
    pub fn token_text(&self, id: u32) -> String {
        self.decode(&[id])
    }

    /// Special tokens are kept: the viewer shows every token it scores.
    fn decode(&self, ids: &[u32]) -> String {
        self.tok.decode(ids, false).unwrap_or_default()
    }
}

/// Streaming detokenizer: [`Detok::push`] returns the text a new token adds.
/// Decodes a short window (the previous emitted segment plus pending ids)
/// rather than the whole history, and holds text back while it ends in an
/// incomplete UTF-8 sequence (byte-level BPE splits multi-byte characters).
#[derive(Default)]
pub struct Detok {
    ids: Vec<u32>,
    prefix: usize,
    read: usize,
}

impl Detok {
    pub fn push(&mut self, codec: &TextCodec, id: u32) -> String {
        self.ids.push(id);
        let before = codec.decode(&self.ids[self.prefix..self.read]);
        let now = codec.decode(&self.ids[self.prefix..]);
        if now.len() <= before.len() || now.ends_with('\u{FFFD}') {
            return String::new();
        }
        let Some(added) = now.get(before.len()..) else {
            return String::new();
        };
        let added = added.to_string();
        self.prefix = self.read;
        self.read = self.ids.len();
        added
    }
}

/// A word-level `tokenizer.json`, with or without ChatML special tokens
/// (vocabulary: hello, world, user, assistant), for tests.
#[doc(hidden)]
pub fn test_tokenizer_json(chatml: bool) -> String {
    let special = if chatml {
        r#","<|im_start|>":5,"<|im_end|>":6"#
    } else {
        ""
    };
    let added = if chatml {
        r#"[{"id":5,"content":"<|im_start|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
           {"id":6,"content":"<|im_end|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}]"#
    } else {
        "[]"
    };
    format!(
        r###"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":{added},"normalizer":null,
        "pre_tokenizer":{{"type":"Whitespace"}},"post_processor":null,
        "decoder":{{"type":"WordPiece","prefix":"##","cleanup":false}},
        "model":{{"type":"WordLevel","vocab":{{"[UNK]":0,"hello":1,"world":2,"user":3,"assistant":4{special}}},"unk_token":"[UNK]"}}}}"###
    )
}

#[cfg(test)]
fn test_codec(chatml: bool) -> TextCodec {
    TextCodec::from_bytes(test_tokenizer_json(chatml).as_bytes()).unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chatml_prompt_wraps_the_turn_and_plain_does_not() {
        let c = test_codec(true);
        assert_eq!(c.chat, ChatFormat::ChatMl { no_think: false });
        assert_eq!(c.chat_prompt("hello", false).unwrap(), vec![5, 3, 1, 6, 5, 4]);
        assert_eq!(c.stop_ids(&[2, 6]), vec![2, 6]);
        assert!(c.is_marker(5) && !c.is_marker(1));
        assert_eq!(c.token_text(5), "<|im_start|>");
        let p = test_codec(false);
        assert_eq!(p.chat_prompt("hello world", false).unwrap(), vec![1, 2]);
    }

    #[test]
    fn streaming_detok_reassembles_the_text() {
        let c = test_codec(false);
        let mut d = Detok::default();
        let pieces: Vec<String> = [1, 2, 1].iter().map(|&id| d.push(&c, id)).collect();
        assert_eq!(pieces.concat(), c.decode(&[1, 2, 1]));
        assert!(pieces.iter().all(|p| !p.is_empty()));
    }
}
