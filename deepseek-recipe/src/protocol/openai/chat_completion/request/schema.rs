use std::fmt;

use deepseek_recipe_core::multimodal::ImageDetail;
use deepseek_recipe_macros::UntaggedDeserialize;
use serde::de::{self, Deserializer, IgnoredAny, MapAccess, SeqAccess, Unexpected, Visitor};
use serde::Deserialize;

pub use crate::protocol::reasoning::{RequestReasoningEffort, ThinkingType};

/// A Chat Completions request. Unknown fields are ignored.
///
/// Conversion resolves the model version through
/// [`ConversionOptions::model_versions_by_name`]; inference execution and tool
/// execution belong to the caller. Client tools, historical tool calls, and
/// image blocks are supported. Server tools are rejected by this adapter.
/// Constrained decoding belongs to the caller.
///
/// [`ConversionOptions::model_versions_by_name`]:
///     crate::request::ConversionOptions::model_versions_by_name
#[derive(Debug, Deserialize)]
pub struct ChatCompletionRequest {
    pub messages: Vec<ChatCompletionRequestMessage>,

    pub model: String,

    /// Validated in [-2, 2], then omitted from the converted request. Extract
    /// before conversion if the backend supports it.
    pub frequency_penalty: Option<f32>,
    /// Whether the response reports the log probability of each output token.
    pub logprobs: Option<bool>,
    /// Number of most likely alternatives per output token, in [0, 20].
    /// Requires `logprobs`.
    pub top_logprobs: Option<u8>,
    pub max_tokens: Option<u32>,
    /// Only one completion per request is supported.
    pub n: Option<u8>,
    /// Validated in [-2, 2], then omitted from the converted request. Extract
    /// before conversion if the backend supports it.
    pub presence_penalty: Option<f32>,
    /// Sampling seed in [0, 2^63), passed through to the caller.
    pub seed: Option<u64>,
    pub stop: Option<ChatCompletionStopSequences>,
    pub stream: Option<bool>,
    pub stream_options: Option<ChatCompletionStreamOptions>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,

    /// Text, JSON object, JSON Schema, or regex output; see
    /// [`ChatCompletionResponseFormat`].
    pub response_format: Option<ChatCompletionResponseFormat>,

    pub tools: Option<Vec<ChatCompletionTool>>,
    /// With tools present, required and named choices require thinking off.
    pub tool_choice: Option<ChatCompletionToolChoiceOption>,

    /// Requested reasoning effort. `none` disables thinking unless `thinking`
    /// enables it.
    pub reasoning_effort: Option<RequestReasoningEffort>,
    /// Explicit thinking overrides reasoning effort and the conversion default.
    pub thinking: Option<ChatCompletionThinking>,
    /// Validated during deserialization and ignored by conversion.
    pub parallel_tool_calls: Option<bool>,
}

/// A request message. `name` is accepted and ignored.
#[derive(Debug)]
pub enum ChatCompletionRequestMessage {
    System {
        content: ChatCompletionRequestContent,
        name: Option<String>,
    },
    User {
        content: ChatCompletionRequestContent,
        name: Option<String>,
    },
    Assistant {
        content: Option<ChatCompletionRequestContent>,
        reasoning_content: Option<String>,
        name: Option<String>,
        tool_calls: Option<Vec<ChatCompletionRequestToolCall>>,
        /// Whether conversion continues this final assistant message as a
        /// prefix continuation instead of starting a new assistant turn.
        prefix: Option<bool>,
    },
    Tool {
        content: ChatCompletionRequestContent,
        tool_call_id: String,
    },
    LatestReminder {
        content: String,
    },
}

impl<'de> Deserialize<'de> for ChatCompletionRequestMessage {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        enum Field {
            Role,
            Content,
            Name,
            ReasoningContent,
            ToolCalls,
            Prefix,
            ToolCallId,
            Ignore,
        }

        impl<'de> Deserialize<'de> for Field {
            fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
            where
                D: Deserializer<'de>,
            {
                struct FieldVisitor;

                impl Visitor<'_> for FieldVisitor {
                    type Value = Field;

                    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                        f.write_str("a message field")
                    }

                    fn visit_str<E>(self, value: &str) -> Result<Field, E>
                    where
                        E: de::Error,
                    {
                        Ok(match value {
                            "role" => Field::Role,
                            "content" => Field::Content,
                            "name" => Field::Name,
                            "reasoning_content" => Field::ReasoningContent,
                            "tool_calls" => Field::ToolCalls,
                            "prefix" => Field::Prefix,
                            "tool_call_id" => Field::ToolCallId,
                            _ => Field::Ignore,
                        })
                    }
                }

                deserializer.deserialize_identifier(FieldVisitor)
            }
        }

        struct MessageVisitor;

        impl<'de> Visitor<'de> for MessageVisitor {
            type Value = ChatCompletionRequestMessage;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a chat completion message object")
            }

            fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut role: Option<String> = None;
                let mut content: Option<Option<ChatCompletionRequestContent>> = None;
                let mut name: Option<Option<String>> = None;
                let mut reasoning_content: Option<Option<String>> = None;
                let mut tool_calls: Option<Option<Vec<ChatCompletionRequestToolCall>>> = None;
                let mut prefix: Option<Option<bool>> = None;
                let mut tool_call_id: Option<Option<String>> = None;

                while let Some(key) = map.next_key::<Field>()? {
                    match key {
                        Field::Role => {
                            if role.is_some() {
                                return Err(de::Error::duplicate_field("role"));
                            }
                            role = Some(map.next_value()?);
                        }
                        Field::Content => {
                            if content.is_some() {
                                return Err(de::Error::duplicate_field("content"));
                            }
                            content = Some(map.next_value()?);
                        }
                        Field::Name => {
                            if name.is_some() {
                                return Err(de::Error::duplicate_field("name"));
                            }
                            name = Some(map.next_value()?);
                        }
                        Field::ReasoningContent => {
                            if reasoning_content.is_some() {
                                return Err(de::Error::duplicate_field("reasoning_content"));
                            }
                            reasoning_content = Some(map.next_value()?);
                        }
                        Field::ToolCalls => {
                            if tool_calls.is_some() {
                                return Err(de::Error::duplicate_field("tool_calls"));
                            }
                            tool_calls = Some(map.next_value()?);
                        }
                        Field::Prefix => {
                            if prefix.is_some() {
                                return Err(de::Error::duplicate_field("prefix"));
                            }
                            prefix = Some(map.next_value()?);
                        }
                        Field::ToolCallId => {
                            if tool_call_id.is_some() {
                                return Err(de::Error::duplicate_field("tool_call_id"));
                            }
                            tool_call_id = Some(map.next_value()?);
                        }
                        Field::Ignore => {
                            let _ = map.next_value::<IgnoredAny>()?;
                        }
                    }
                }

                let role = role.ok_or_else(|| de::Error::missing_field("role"))?;
                let require_content = |content: Option<Option<ChatCompletionRequestContent>>| -> Result<ChatCompletionRequestContent, A::Error> {
                    match content {
                        Some(Some(c)) => Ok(c),
                        Some(None) => Err(de::Error::custom("content should be a string or a list")),
                        None => Err(de::Error::missing_field("content")),
                    }
                };
                match role.as_str() {
                    "system" => Ok(ChatCompletionRequestMessage::System {
                        content: require_content(content)?,
                        name: name.flatten(),
                    }),
                    "user" => Ok(ChatCompletionRequestMessage::User {
                        content: require_content(content)?,
                        name: name.flatten(),
                    }),
                    "assistant" => Ok(ChatCompletionRequestMessage::Assistant {
                        content: content.flatten(),
                        reasoning_content: reasoning_content.flatten(),
                        name: name.flatten(),
                        tool_calls: tool_calls.flatten(),
                        prefix: prefix.flatten(),
                    }),
                    "tool" => {
                        let tool_call_id = match tool_call_id {
                            Some(Some(id)) => id,
                            Some(None) => {
                                return Err(de::Error::invalid_type(Unexpected::Unit, &"a string"));
                            }
                            None => return Err(de::Error::missing_field("tool_call_id")),
                        };
                        Ok(ChatCompletionRequestMessage::Tool {
                            content: require_content(content)?,
                            tool_call_id,
                        })
                    }
                    "latest_reminder" => {
                        let content = match content {
                            Some(Some(ChatCompletionRequestContent::String(s))) => s,
                            Some(Some(ChatCompletionRequestContent::List(_))) => {
                                return Err(de::Error::invalid_type(Unexpected::Seq, &"a string"));
                            }
                            Some(None) => {
                                return Err(de::Error::invalid_type(Unexpected::Unit, &"a string"));
                            }
                            None => return Err(de::Error::missing_field("content")),
                        };
                        Ok(ChatCompletionRequestMessage::LatestReminder { content })
                    }
                    other => Err(de::Error::unknown_variant(
                        other,
                        &["system", "user", "assistant", "tool", "latest_reminder"],
                    )),
                }
            }
        }

        deserializer.deserialize_map(MessageVisitor)
    }
}

#[derive(Debug, Deserialize)]
pub struct ChatCompletionRequestToolCall {
    pub id: String,
    pub r#type: ChatCompletionToolType,
    pub function: ChatCompletionRequestFunctionCall,
}

#[derive(Debug, Deserialize)]
pub struct ChatCompletionRequestFunctionCall {
    pub name: String,
    pub arguments: String,
}

#[derive(Debug)]
pub enum ChatCompletionRequestContent {
    String(String),
    List(Vec<ChatCompletionRequestContentBlock>),
}

impl<'de> Deserialize<'de> for ChatCompletionRequestContent {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct ContentVisitor;

        impl<'de> Visitor<'de> for ContentVisitor {
            type Value = ChatCompletionRequestContent;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("content should be a string or a list")
            }

            fn visit_str<E>(self, v: &str) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                Ok(ChatCompletionRequestContent::String(v.to_owned()))
            }

            fn visit_string<E>(self, v: String) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                Ok(ChatCompletionRequestContent::String(v))
            }

            fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
            where
                A: SeqAccess<'de>,
            {
                let mut blocks = Vec::with_capacity(seq.size_hint().unwrap_or(0));
                while let Some(block) = seq.next_element()? {
                    blocks.push(block);
                }
                Ok(ChatCompletionRequestContent::List(blocks))
            }
        }

        deserializer.deserialize_any(ContentVisitor)
    }
}

#[derive(Debug, Deserialize)]
pub struct ChatCompletionImageUrl {
    /// HTTP URL or base64 data URL. A value that does not start with `http`
    /// is a data URL, which system, user, and tool content require to carry a
    /// `base64` body.
    pub url: String,
    #[serde(default)]
    pub detail: Option<ImageDetail>,
}

#[derive(Debug)]
pub enum ChatCompletionRequestContentBlock {
    Text {
        text: String,
    },
    ImageUrl {
        image_url: ChatCompletionImageUrl,
    },
    /// One image carried as a base64 data URL in `file_data`. `file_id` is
    /// rejected during conversion; the filename is accepted and ignored.
    File {
        file_id: Option<String>,
        file_data: Option<String>,
        filename: Option<String>,
    },
}

impl<'de> Deserialize<'de> for ChatCompletionRequestContentBlock {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        enum Field {
            Type,
            Text,
            ImageUrl,
            FileId,
            FileData,
            Filename,
            Ignore,
        }

        impl<'de> Deserialize<'de> for Field {
            fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
            where
                D: Deserializer<'de>,
            {
                struct FieldVisitor;

                impl Visitor<'_> for FieldVisitor {
                    type Value = Field;

                    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                        f.write_str("a content block field")
                    }

                    fn visit_str<E>(self, value: &str) -> Result<Field, E>
                    where
                        E: de::Error,
                    {
                        Ok(match value {
                            "type" => Field::Type,
                            "text" => Field::Text,
                            "image_url" => Field::ImageUrl,
                            "file_id" => Field::FileId,
                            "file_data" => Field::FileData,
                            "filename" => Field::Filename,
                            _ => Field::Ignore,
                        })
                    }
                }

                deserializer.deserialize_identifier(FieldVisitor)
            }
        }

        struct BlockVisitor;

        impl<'de> Visitor<'de> for BlockVisitor {
            type Value = ChatCompletionRequestContentBlock;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a content block object")
            }

            fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut block_type: Option<String> = None;
                let mut text: Option<String> = None;
                let mut image_url: Option<ChatCompletionImageUrl> = None;
                let mut file_id: Option<Option<String>> = None;
                let mut file_data: Option<Option<String>> = None;
                let mut filename: Option<Option<String>> = None;

                while let Some(key) = map.next_key::<Field>()? {
                    match key {
                        Field::Type => {
                            if block_type.is_some() {
                                return Err(de::Error::duplicate_field("type"));
                            }
                            block_type = Some(map.next_value()?);
                        }
                        Field::Text => {
                            if text.is_some() {
                                return Err(de::Error::duplicate_field("text"));
                            }
                            text = Some(map.next_value()?);
                        }
                        Field::ImageUrl => {
                            if image_url.is_some() {
                                return Err(de::Error::duplicate_field("image_url"));
                            }
                            image_url = Some(map.next_value()?);
                        }
                        Field::FileId => {
                            if file_id.is_some() {
                                return Err(de::Error::duplicate_field("file_id"));
                            }
                            file_id = Some(map.next_value()?);
                        }
                        Field::FileData => {
                            if file_data.is_some() {
                                return Err(de::Error::duplicate_field("file_data"));
                            }
                            file_data = Some(map.next_value()?);
                        }
                        Field::Filename => {
                            if filename.is_some() {
                                return Err(de::Error::duplicate_field("filename"));
                            }
                            filename = Some(map.next_value()?);
                        }
                        Field::Ignore => {
                            let _ = map.next_value::<IgnoredAny>()?;
                        }
                    }
                }

                let block_type = block_type.ok_or_else(|| de::Error::missing_field("type"))?;
                match block_type.as_str() {
                    "text" => Ok(ChatCompletionRequestContentBlock::Text {
                        text: text.ok_or_else(|| de::Error::missing_field("text"))?,
                    }),
                    "image_url" => Ok(ChatCompletionRequestContentBlock::ImageUrl {
                        image_url: image_url
                            .ok_or_else(|| de::Error::missing_field("image_url"))?,
                    }),
                    "file" => Ok(ChatCompletionRequestContentBlock::File {
                        file_id: file_id.flatten(),
                        file_data: file_data.flatten(),
                        filename: filename.flatten(),
                    }),
                    other => Err(de::Error::unknown_variant(
                        other,
                        &["text", "image_url", "file"],
                    )),
                }
            }
        }

        deserializer.deserialize_map(BlockVisitor)
    }
}

/// One stop sequence or a list of stop sequences.
#[derive(Debug, Clone)]
pub enum ChatCompletionStopSequences {
    Array(Vec<String>),
    String(String),
}

impl<'de> Deserialize<'de> for ChatCompletionStopSequences {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct StopVisitor;

        impl<'de> Visitor<'de> for StopVisitor {
            type Value = ChatCompletionStopSequences;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("expected a string or a list")
            }

            fn visit_str<E>(self, v: &str) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                Ok(ChatCompletionStopSequences::String(v.to_owned()))
            }

            fn visit_string<E>(self, v: String) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                Ok(ChatCompletionStopSequences::String(v))
            }

            fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
            where
                A: SeqAccess<'de>,
            {
                let mut values = Vec::with_capacity(seq.size_hint().unwrap_or(0));
                while let Some(v) = seq.next_element()? {
                    values.push(v);
                }
                Ok(ChatCompletionStopSequences::Array(values))
            }
        }

        deserializer.deserialize_any(StopVisitor)
    }
}

impl From<ChatCompletionStopSequences> for Vec<String> {
    fn from(value: ChatCompletionStopSequences) -> Self {
        match value {
            ChatCompletionStopSequences::Array(values) => values,
            ChatCompletionStopSequences::String(value) => vec![value],
        }
    }
}

#[derive(Debug, Deserialize)]
pub struct ChatCompletionStreamOptions {
    /// Include a null usage field before the final chunk. The final chunk
    /// carries usage regardless of this setting.
    pub include_usage: Option<bool>,
}

/// The requested answer format. Conversion validates the schema of
/// `json_schema` and passes `regex` through; the caller enforces either one
/// during inference.
#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ChatCompletionResponseFormat {
    JsonObject,
    JsonSchema {
        json_schema: ChatCompletionResponseFormatJsonSchema,
    },
    Regex {
        regex: String,
    },
    Text,
}

#[derive(Debug, Deserialize)]
pub struct ChatCompletionResponseFormatJsonSchema {
    pub schema: serde_json::Value,
    pub name: Option<String>,
    pub strict: Option<bool>,
}

#[derive(Debug, Deserialize)]
pub struct ChatCompletionTool {
    pub r#type: ChatCompletionToolType,
    pub function: ChatCompletionFunctionDefinition,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChatCompletionToolType {
    Function,
}

#[derive(Debug, Deserialize)]
pub struct ChatCompletionFunctionDefinition {
    pub name: String,
    pub description: Option<String>,
    /// A JSON Schema of type object. Omission renders an empty schema.
    pub parameters: Option<serde_json::Value>,
    /// With `true`, conversion normalizes [`parameters`](Self::parameters) as
    /// strict tool parameters. Conversion passes the flag through in the tool
    /// definition; enforcement during inference belongs to the caller.
    pub strict: Option<bool>,
}

#[derive(Debug, UntaggedDeserialize)]
#[untagged_deserialize(error = "expected one of `none`, `auto`, `required` or a tool")]
pub enum ChatCompletionToolChoiceOption {
    #[untagged_deserialize(value = "none")]
    None,
    #[untagged_deserialize(value = "auto")]
    Auto,
    #[untagged_deserialize(value = "required")]
    Required,
    #[untagged_deserialize(field = "type")]
    Named {
        r#type: ChatCompletionToolType,
        function: ChatCompletionToolChoiceFunction,
    },
}

#[derive(Debug, Deserialize)]
pub struct ChatCompletionToolChoiceFunction {
    pub name: String,
}

/// Optional thinking control for DeepSeek-compatible requests.
#[derive(Debug, Deserialize)]
pub struct ChatCompletionThinking {
    pub r#type: ThinkingType,
    /// Deserialized for the caller; conversion leaves this setting unused.
    pub budget_tokens: Option<u64>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_pass_message_handles_arbitrary_field_order_and_null_content() {
        // `content` before `role`, unknown fields ignored.
        let msg: ChatCompletionRequestMessage = serde_json::from_str(
            r#"{"content":[{"text":"hi","type":"text","extra":123}],"extra":true,"role":"user"}"#,
        )
        .unwrap();
        assert!(matches!(
            msg,
            ChatCompletionRequestMessage::User {
                content: ChatCompletionRequestContent::List(_),
                ..
            }
        ));

        // `assistant` accepts null content.
        let asst: ChatCompletionRequestMessage =
            serde_json::from_str(r#"{"role":"assistant","content":null}"#,).unwrap();
        assert!(matches!(
            asst,
            ChatCompletionRequestMessage::Assistant { content: None, .. }
        ));

        // `user` rejects null content.
        assert!(
            serde_json::from_str::<ChatCompletionRequestMessage>(
                r#"{"role":"user","content":null}"#,
            )
            .is_err()
        );

        // `latest_reminder` rejects list content.
        assert!(
            serde_json::from_str::<ChatCompletionRequestMessage>(
                r#"{"role":"latest_reminder","content":[{"type":"text","text":"x"}]}"#,
            )
            .is_err()
        );
    }
}
