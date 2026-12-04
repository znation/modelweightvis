//! Tokenizer glue for the live loop: encoding text to read, wrapping a user
//! prompt for generation, and streaming detokenization.

use std::collections::HashSet;
use std::path::Path;

use anyhow::anyhow;
use tokenizers::Tokenizer;

pub struct TextCodec {
    tok: Tokenizer,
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
    Plain,
}

impl TextCodec {
    pub fn load(model_dir: &Path) -> anyhow::Result<Self> {
        let path = model_dir.join("tokenizer.json");
        let tok =
            Tokenizer::from_file(&path).map_err(|e| anyhow!("loading {}: {e}", path.display()))?;
        let chat = if tok.token_to_id("<|im_start|>").is_some() {
            ChatFormat::ChatMl {
                no_think: tok.token_to_id("<think>").is_some(),
            }
        } else {
            ChatFormat::Plain
        };
        let markers = tok.get_added_tokens_decoder().keys().copied().collect();
        Ok(Self { tok, chat, markers })
    }

    /// Token ids of `text` as written (no BOS/EOS added).
    pub fn encode(&self, text: &str) -> anyhow::Result<Vec<u32>> {
        let enc = self
            .tok
            .encode(text, false)
            .map_err(|e| anyhow!("tokenizing: {e}"))?;
        Ok(enc.get_ids().to_vec())
    }

    /// Token ids of a single-turn chat prompt ending where the reply starts.
    pub fn chat_prompt(&self, user: &str) -> anyhow::Result<Vec<u32>> {
        match self.chat {
            ChatFormat::ChatMl { no_think } => {
                let think = if no_think {
                    "<think>\n\n</think>\n\n"
                } else {
                    ""
                };
                self.encode(&format!(
                    "<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n{think}"
                ))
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
pub struct Detok<'a> {
    codec: &'a TextCodec,
    ids: Vec<u32>,
    prefix: usize,
    read: usize,
}

impl<'a> Detok<'a> {
    pub fn new(codec: &'a TextCodec) -> Self {
        Self {
            codec,
            ids: Vec::new(),
            prefix: 0,
            read: 0,
        }
    }

    pub fn push(&mut self, id: u32) -> String {
        self.ids.push(id);
        let before = self.codec.decode(&self.ids[self.prefix..self.read]);
        let now = self.codec.decode(&self.ids[self.prefix..]);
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

/// A word-level tokenizer, with or without ChatML special tokens.
#[cfg(test)]
pub(super) fn test_codec(dir: &Path, chatml: bool) -> TextCodec {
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
    let json = format!(
        r###"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":{added},"normalizer":null,
        "pre_tokenizer":{{"type":"Whitespace"}},"post_processor":null,
        "decoder":{{"type":"WordPiece","prefix":"##","cleanup":false}},
        "model":{{"type":"WordLevel","vocab":{{"[UNK]":0,"hello":1,"world":2,"user":3,"assistant":4{special}}},"unk_token":"[UNK]"}}}}"###
    );
    std::fs::write(dir.join("tokenizer.json"), json).unwrap();
    TextCodec::load(dir).unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chatml_prompt_wraps_the_turn_and_plain_does_not() {
        let dir = tempfile::tempdir().unwrap();
        let c = test_codec(dir.path(), true);
        assert_eq!(c.chat, ChatFormat::ChatMl { no_think: false });
        assert_eq!(c.chat_prompt("hello").unwrap(), vec![5, 3, 1, 6, 5, 4]);
        assert_eq!(c.stop_ids(&[2, 6]), vec![2, 6]);
        assert!(c.is_marker(5) && !c.is_marker(1));
        assert_eq!(c.token_text(5), "<|im_start|>");
        let dir2 = tempfile::tempdir().unwrap();
        let p = test_codec(dir2.path(), false);
        assert_eq!(p.chat_prompt("hello world").unwrap(), vec![1, 2]);
    }

    #[test]
    fn streaming_detok_reassembles_the_text() {
        let dir = tempfile::tempdir().unwrap();
        let c = test_codec(dir.path(), false);
        let mut d = Detok::new(&c);
        let pieces: Vec<String> = [1, 2, 1].iter().map(|&id| d.push(id)).collect();
        assert_eq!(pieces.concat(), c.decode(&[1, 2, 1]));
        assert!(pieces.iter().all(|p| !p.is_empty()));
    }
}
