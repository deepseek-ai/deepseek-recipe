use std::fmt;

use deepseek_recipe_core::multimodal::ImageMediaType;
use serde::de::{self, Deserializer, IgnoredAny, MapAccess, SeqAccess, Visitor};
use serde::Deserialize;

pub use crate::protocol::reasoning::{RequestReasoningEffort, ThinkingType};

/// An Anthropic Messages request. Unknown top-level fields are ignored.
///
/// Conversion resolves the model version through
/// [`ConversionOptions::model_versions_by_name`]; inference execution, tool
/// execution, and usage accounting belong to the caller. Images are supported.
/// Document blocks become the text
/// `[Unsupported document type: {media_type}]`; their contents are discarded.
/// `web_search` server tools are rejected by default; see
/// [`crate::request::WebSearchBehavior`].
///
/// [`ConversionOptions::model_versions_by_name`]:
///     crate::request::ConversionOptions::model_versions_by_name
#[derive(Debug, Deserialize)]
pub struct MessagesRequest {
    pub model: String,
    pub messages: Vec<MessagesMessage>,
    pub system: Option<MessagesSystemContent>,
    pub max_tokens: Option<u32>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub stop_sequences: Option<Vec<String>>,
    pub stream: Option<bool>,
    pub tools: Option<Vec<MessagesTool>>,
    pub tool_choice: Option<MessagesToolChoice>,
    pub thinking: Option<MessagesThinking>,
    pub output_config: Option<MessagesOutputConfig>,
    /// Validated during deserialization and ignored by conversion.
    pub metadata: Option<MessagesMetadata>,
}

/// Request metadata.
#[derive(Debug, Deserialize)]
pub struct MessagesMetadata {
    pub user_id: Option<String>,
}

#[derive(Debug)]
pub enum MessagesMessage {
    User(MessagesContent),
    Assistant(MessagesContent),
    System(MessagesContent),
}

impl<'de> Deserialize<'de> for MessagesMessage {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        enum Field {
            Role,
            Content,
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
                            _ => Field::Ignore,
                        })
                    }
                }

                deserializer.deserialize_identifier(FieldVisitor)
            }
        }

        struct MessageVisitor;

        impl<'de> Visitor<'de> for MessageVisitor {
            type Value = MessagesMessage;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("an anthropic message object")
            }

            fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut role: Option<String> = None;
                let mut content: Option<MessagesContent> = None;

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
                        Field::Ignore => {
                            let _ = map.next_value::<IgnoredAny>()?;
                        }
                    }
                }

                let role = role.ok_or_else(|| de::Error::missing_field("role"))?;
                let content = content.ok_or_else(|| de::Error::missing_field("content"))?;
                match role.as_str() {
                    "user" => Ok(MessagesMessage::User(content)),
                    "assistant" => Ok(MessagesMessage::Assistant(content)),
                    "system" => Ok(MessagesMessage::System(content)),
                    other => Err(de::Error::unknown_variant(
                        other,
                        &["user", "assistant", "system"],
                    )),
                }
            }
        }

        deserializer.deserialize_map(MessageVisitor)
    }
}

#[derive(Debug)]
pub enum MessagesContent {
    Raw(String),
    Blocks(Vec<MessagesContentBlock>),
}

impl<'de> Deserialize<'de> for MessagesContent {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct ContentVisitor;

        impl<'de> Visitor<'de> for ContentVisitor {
            type Value = MessagesContent;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("expected a string or a list")
            }

            fn visit_str<E>(self, v: &str) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                Ok(MessagesContent::Raw(v.to_owned()))
            }

            fn visit_string<E>(self, v: String) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                Ok(MessagesContent::Raw(v))
            }

            fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
            where
                A: SeqAccess<'de>,
            {
                let mut blocks = Vec::with_capacity(seq.size_hint().unwrap_or(0));
                while let Some(block) = seq.next_element()? {
                    blocks.push(block);
                }
                Ok(MessagesContent::Blocks(blocks))
            }
        }

        deserializer.deserialize_any(ContentVisitor)
    }
}

/// The top-level `system` field: a string or a list of text blocks.
#[derive(Debug)]
pub enum MessagesSystemContent {
    Raw(String),
    Blocks(Vec<MessagesSystemBlock>),
}

impl<'de> Deserialize<'de> for MessagesSystemContent {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct SystemContentVisitor;

        impl<'de> Visitor<'de> for SystemContentVisitor {
            type Value = MessagesSystemContent;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("expected a string or a list")
            }

            fn visit_str<E>(self, v: &str) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                Ok(MessagesSystemContent::Raw(v.to_owned()))
            }

            fn visit_string<E>(self, v: String) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                Ok(MessagesSystemContent::Raw(v))
            }

            fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
            where
                A: SeqAccess<'de>,
            {
                let mut blocks = Vec::with_capacity(seq.size_hint().unwrap_or(0));
                while let Some(block) = seq.next_element()? {
                    blocks.push(block);
                }
                Ok(MessagesSystemContent::Blocks(blocks))
            }
        }

        deserializer.deserialize_any(SystemContentVisitor)
    }
}

#[derive(Debug)]
pub enum MessagesSystemBlock {
    Text { text: String },
}

impl<'de> Deserialize<'de> for MessagesSystemBlock {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        enum Field {
            Type,
            Text,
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
                        f.write_str("a system block field")
                    }
                    fn visit_str<E: de::Error>(self, v: &str) -> Result<Field, E> {
                        Ok(match v {
                            "type" => Field::Type,
                            "text" => Field::Text,
                            _ => Field::Ignore,
                        })
                    }
                }
                deserializer.deserialize_identifier(FieldVisitor)
            }
        }

        struct BlockVisitor;
        impl<'de> Visitor<'de> for BlockVisitor {
            type Value = MessagesSystemBlock;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a system block object")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut block_type: Option<String> = None;
                let mut text: Option<String> = None;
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
                        Field::Ignore => {
                            let _ = map.next_value::<IgnoredAny>()?;
                        }
                    }
                }
                let block_type = block_type.ok_or_else(|| de::Error::missing_field("type"))?;
                match block_type.as_str() {
                    "text" => Ok(MessagesSystemBlock::Text {
                        text: text.ok_or_else(|| de::Error::missing_field("text"))?,
                    }),
                    other => Err(de::Error::unknown_variant(other, &["text"])),
                }
            }
        }
        deserializer.deserialize_map(BlockVisitor)
    }
}

/// The content of a `tool_result` block.
#[derive(Debug)]
pub enum MessagesToolResultContent {
    Raw(String),
    Blocks(Vec<MessagesToolResultBlock>),
}

impl<'de> Deserialize<'de> for MessagesToolResultContent {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct ToolResultContentVisitor;

        impl<'de> Visitor<'de> for ToolResultContentVisitor {
            type Value = MessagesToolResultContent;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("expected a string or a list")
            }

            fn visit_str<E>(self, v: &str) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                Ok(MessagesToolResultContent::Raw(v.to_owned()))
            }

            fn visit_string<E>(self, v: String) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                Ok(MessagesToolResultContent::Raw(v))
            }

            fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
            where
                A: SeqAccess<'de>,
            {
                let mut blocks = Vec::with_capacity(seq.size_hint().unwrap_or(0));
                while let Some(block) = seq.next_element()? {
                    blocks.push(block);
                }
                Ok(MessagesToolResultContent::Blocks(blocks))
            }
        }

        deserializer.deserialize_any(ToolResultContentVisitor)
    }
}

#[derive(Debug)]
pub enum MessagesToolResultBlock {
    Text {
        text: String,
    },
    Image {
        source: MessagesImageSource,
    },
    /// Conversion writes the unsupported-document text in place of a document.
    Document {
        source: MessagesDocumentSource,
    },
    /// Conversion writes the referenced tool name as plain text.
    ToolReference {
        tool_name: String,
    },
}

impl<'de> Deserialize<'de> for MessagesToolResultBlock {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        enum Field {
            Type,
            Text,
            Source,
            ToolName,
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
                        f.write_str("a tool result block field")
                    }
                    fn visit_str<E: de::Error>(self, v: &str) -> Result<Field, E> {
                        Ok(match v {
                            "type" => Field::Type,
                            "text" => Field::Text,
                            "source" => Field::Source,
                            "tool_name" => Field::ToolName,
                            _ => Field::Ignore,
                        })
                    }
                }
                deserializer.deserialize_identifier(FieldVisitor)
            }
        }

        struct BlockVisitor;
        impl<'de> Visitor<'de> for BlockVisitor {
            type Value = MessagesToolResultBlock;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a tool result block object")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut block_type: Option<String> = None;
                let mut text: Option<String> = None;
                let mut image_source: Option<MessagesImageSource> = None;
                let mut doc_source: Option<MessagesDocumentSource> = None;
                let mut raw_source: Option<serde_json::Value> = None;
                let mut tool_name: Option<String> = None;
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
                        Field::Source => {
                            if image_source.is_some() || doc_source.is_some() || raw_source.is_some() {
                                return Err(de::Error::duplicate_field("source"));
                            }
                            match block_type.as_deref() {
                                Some("image") => image_source = Some(map.next_value()?),
                                Some("document") => doc_source = Some(map.next_value()?),
                                _ => raw_source = Some(map.next_value()?),
                            }
                        }
                        Field::ToolName => {
                            if tool_name.is_some() {
                                return Err(de::Error::duplicate_field("tool_name"));
                            }
                            tool_name = Some(map.next_value()?);
                        }
                        Field::Ignore => {
                            let _ = map.next_value::<IgnoredAny>()?;
                        }
                    }
                }
                let block_type = block_type.ok_or_else(|| de::Error::missing_field("type"))?;
                match block_type.as_str() {
                    "text" => Ok(MessagesToolResultBlock::Text {
                        text: text.ok_or_else(|| de::Error::missing_field("text"))?,
                    }),
                    "image" => {
                        let source = if let Some(s) = image_source {
                            s
                        } else if let Some(raw) = raw_source {
                            MessagesImageSource::deserialize(raw).map_err(de::Error::custom)?
                        } else {
                            return Err(de::Error::missing_field("source"));
                        };
                        Ok(MessagesToolResultBlock::Image { source })
                    }
                    "document" => {
                        let source = if let Some(s) = doc_source {
                            s
                        } else if let Some(raw) = raw_source {
                            MessagesDocumentSource::deserialize(raw).map_err(de::Error::custom)?
                        } else {
                            return Err(de::Error::missing_field("source"));
                        };
                        Ok(MessagesToolResultBlock::Document { source })
                    }
                    "tool_reference" => Ok(MessagesToolResultBlock::ToolReference {
                        tool_name: tool_name.ok_or_else(|| de::Error::missing_field("tool_name"))?,
                    }),
                    other => Err(de::Error::unknown_variant(
                        other,
                        &["text", "image", "document", "tool_reference"],
                    )),
                }
            }
        }
        deserializer.deserialize_map(BlockVisitor)
    }
}

/// One image referenced by inline data, URL, or file identifier. A file
/// identifier requires a file service and is rejected during conversion.
#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum MessagesImageSource {
    Base64 {
        media_type: MessagesImageMediaType,
        data: String,
    },
    Url {
        url: String,
    },
    File {
        file_id: String,
    },
}

/// A supported image media type, matched exactly. `image/jpg` is an alias of
/// `image/jpeg`.
#[derive(Debug, Clone, Copy, Deserialize)]
pub enum MessagesImageMediaType {
    #[serde(rename = "image/jpeg", alias = "image/jpg")]
    Jpeg,
    #[serde(rename = "image/png")]
    Png,
    #[serde(rename = "image/gif")]
    Gif,
    #[serde(rename = "image/webp")]
    Webp,
}

impl From<MessagesImageMediaType> for ImageMediaType {
    fn from(media_type: MessagesImageMediaType) -> Self {
        match media_type {
            MessagesImageMediaType::Jpeg => Self::Jpeg,
            MessagesImageMediaType::Png => Self::Png,
            MessagesImageMediaType::Gif => Self::Gif,
            MessagesImageMediaType::Webp => Self::Webp,
        }
    }
}

#[derive(Debug, Deserialize)]
pub struct MessagesDocumentSource {
    pub media_type: Option<String>,
}

#[derive(Debug)]
pub enum MessagesContentBlock {
    Text {
        text: String,
    },
    Image {
        source: MessagesImageSource,
    },
    /// Conversion writes the unsupported-document text in place of a document.
    Document {
        source: MessagesDocumentSource,
    },
    Thinking {
        /// Signature data available to the caller before conversion.
        signature: Option<String>,
        thinking: String,
    },
    /// A server tool invocation. Assistant messages only; dropped or rejected
    /// per [`crate::request::ConversionOptions::messages_web_search`].
    ServerToolUse {
        id: String,
        name: String,
        input: serde_json::Value,
    },
    ToolUse {
        id: String,
        name: String,
        input: serde_json::Value,
    },
    ToolResult {
        tool_use_id: String,
        content: Option<MessagesToolResultContent>,
        /// Accepted for compatibility; the result text is preserved either way.
        is_error: Option<bool>,
    },
    /// A server tool result. Assistant messages only; dropped or rejected per
    /// [`crate::request::ConversionOptions::messages_web_search`].
    WebSearchToolResult {
        tool_use_id: String,
        content: serde_json::Value,
    },
    ToolAddition {
        tool: MessagesToolReference,
    },
}

impl<'de> Deserialize<'de> for MessagesContentBlock {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        enum Field {
            Type,
            Text,
            Source,
            Signature,
            Thinking,
            Id,
            Name,
            Input,
            ToolUseId,
            Content,
            IsError,
            Tool,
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
                    fn visit_str<E: de::Error>(self, v: &str) -> Result<Field, E> {
                        Ok(match v {
                            "type" => Field::Type,
                            "text" => Field::Text,
                            "source" => Field::Source,
                            "signature" => Field::Signature,
                            "thinking" => Field::Thinking,
                            "id" => Field::Id,
                            "name" => Field::Name,
                            "input" => Field::Input,
                            "tool_use_id" => Field::ToolUseId,
                            "content" => Field::Content,
                            "is_error" => Field::IsError,
                            "tool" => Field::Tool,
                            _ => Field::Ignore,
                        })
                    }
                }
                deserializer.deserialize_identifier(FieldVisitor)
            }
        }

        struct BlockVisitor;
        impl<'de> Visitor<'de> for BlockVisitor {
            type Value = MessagesContentBlock;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a content block object")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut block_type: Option<String> = None;
                let mut text: Option<String> = None;
                let mut image_source: Option<MessagesImageSource> = None;
                let mut doc_source: Option<MessagesDocumentSource> = None;
                let mut raw_source: Option<serde_json::Value> = None;
                let mut signature: Option<Option<String>> = None;
                let mut thinking: Option<String> = None;
                let mut id: Option<String> = None;
                let mut name: Option<String> = None;
                let mut input: Option<serde_json::Value> = None;
                let mut tool_use_id: Option<String> = None;
                let mut tool_result_content: Option<Option<MessagesToolResultContent>> = None;
                let mut raw_content: Option<serde_json::Value> = None;
                let mut is_error: Option<Option<bool>> = None;
                let mut tool: Option<MessagesToolReference> = None;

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
                        Field::Source => {
                            if image_source.is_some() || doc_source.is_some() || raw_source.is_some() {
                                return Err(de::Error::duplicate_field("source"));
                            }
                            match block_type.as_deref() {
                                Some("image") => image_source = Some(map.next_value()?),
                                Some("document") => doc_source = Some(map.next_value()?),
                                _ => raw_source = Some(map.next_value()?),
                            }
                        }
                        Field::Signature => {
                            if signature.is_some() {
                                return Err(de::Error::duplicate_field("signature"));
                            }
                            signature = Some(map.next_value()?);
                        }
                        Field::Thinking => {
                            if thinking.is_some() {
                                return Err(de::Error::duplicate_field("thinking"));
                            }
                            thinking = Some(map.next_value()?);
                        }
                        Field::Id => {
                            if id.is_some() {
                                return Err(de::Error::duplicate_field("id"));
                            }
                            id = Some(map.next_value()?);
                        }
                        Field::Name => {
                            if name.is_some() {
                                return Err(de::Error::duplicate_field("name"));
                            }
                            name = Some(map.next_value()?);
                        }
                        Field::Input => {
                            if input.is_some() {
                                return Err(de::Error::duplicate_field("input"));
                            }
                            input = Some(map.next_value()?);
                        }
                        Field::ToolUseId => {
                            if tool_use_id.is_some() {
                                return Err(de::Error::duplicate_field("tool_use_id"));
                            }
                            tool_use_id = Some(map.next_value()?);
                        }
                        Field::Content => {
                            if tool_result_content.is_some() || raw_content.is_some() {
                                return Err(de::Error::duplicate_field("content"));
                            }
                            match block_type.as_deref() {
                                Some("tool_result") => tool_result_content = Some(map.next_value()?),
                                _ => raw_content = Some(map.next_value()?),
                            }
                        }
                        Field::IsError => {
                            if is_error.is_some() {
                                return Err(de::Error::duplicate_field("is_error"));
                            }
                            is_error = Some(map.next_value()?);
                        }
                        Field::Tool => {
                            if tool.is_some() {
                                return Err(de::Error::duplicate_field("tool"));
                            }
                            tool = Some(map.next_value()?);
                        }
                        Field::Ignore => {
                            let _ = map.next_value::<IgnoredAny>()?;
                        }
                    }
                }

                let block_type = block_type.ok_or_else(|| de::Error::missing_field("type"))?;
                match block_type.as_str() {
                    "text" => Ok(MessagesContentBlock::Text {
                        text: text.ok_or_else(|| de::Error::missing_field("text"))?,
                    }),
                    "image" => {
                        let source = if let Some(s) = image_source {
                            s
                        } else if let Some(raw) = raw_source {
                            MessagesImageSource::deserialize(raw).map_err(de::Error::custom)?
                        } else {
                            return Err(de::Error::missing_field("source"));
                        };
                        Ok(MessagesContentBlock::Image { source })
                    }
                    "document" => {
                        let source = if let Some(s) = doc_source {
                            s
                        } else if let Some(raw) = raw_source {
                            MessagesDocumentSource::deserialize(raw).map_err(de::Error::custom)?
                        } else {
                            return Err(de::Error::missing_field("source"));
                        };
                        Ok(MessagesContentBlock::Document { source })
                    }
                    "thinking" => Ok(MessagesContentBlock::Thinking {
                        signature: signature.flatten(),
                        thinking: thinking.ok_or_else(|| de::Error::missing_field("thinking"))?,
                    }),
                    "server_tool_use" => Ok(MessagesContentBlock::ServerToolUse {
                        id: id.ok_or_else(|| de::Error::missing_field("id"))?,
                        name: name.ok_or_else(|| de::Error::missing_field("name"))?,
                        input: input.unwrap_or(serde_json::Value::Null),
                    }),
                    "tool_use" => Ok(MessagesContentBlock::ToolUse {
                        id: id.ok_or_else(|| de::Error::missing_field("id"))?,
                        name: name.ok_or_else(|| de::Error::missing_field("name"))?,
                        input: input.unwrap_or(serde_json::Value::Null),
                    }),
                    "tool_result" => {
                        let content = if let Some(c) = tool_result_content {
                            c
                        } else if let Some(raw) = raw_content {
                            Option::<MessagesToolResultContent>::deserialize(raw)
                                .map_err(de::Error::custom)?
                        } else {
                            None
                        };
                        Ok(MessagesContentBlock::ToolResult {
                            tool_use_id: tool_use_id
                                .ok_or_else(|| de::Error::missing_field("tool_use_id"))?,
                            content,
                            is_error: is_error.flatten(),
                        })
                    }
                    "web_search_tool_result" => {
                        let content = raw_content.unwrap_or(serde_json::Value::Null);
                        Ok(MessagesContentBlock::WebSearchToolResult {
                            tool_use_id: tool_use_id
                                .ok_or_else(|| de::Error::missing_field("tool_use_id"))?,
                            content,
                        })
                    }
                    "tool_addition" => Ok(MessagesContentBlock::ToolAddition {
                        tool: tool.ok_or_else(|| de::Error::missing_field("tool"))?,
                    }),
                    other => Err(de::Error::unknown_variant(
                        other,
                        &[
                            "text",
                            "image",
                            "document",
                            "thinking",
                            "server_tool_use",
                            "tool_use",
                            "tool_result",
                            "web_search_tool_result",
                            "tool_addition",
                        ],
                    )),
                }
            }
        }
        deserializer.deserialize_map(BlockVisitor)
    }
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum MessagesToolReference {
    ToolReference { name: String },
}

/// A tool declaration. An object with a `type` field is a server tool; any
/// other object is a client tool and requires `name`.
#[derive(Debug)]
pub enum MessagesTool {
    /// A `type` starting with `web_search` is dropped or rejected per
    /// [`crate::request::ConversionOptions::messages_web_search`]; other types
    /// are rejected as unsupported.
    Server(MessagesServerTool),
    Client {
        name: String,
        description: Option<String>,
        /// The input schema; a missing schema is `null` and fails validation.
        input_schema: serde_json::Value,
        defer_loading: Option<bool>,
    },
}

impl<'de> Deserialize<'de> for MessagesTool {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        enum Field {
            Type,
            Name,
            Description,
            InputSchema,
            DeferLoading,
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
                        f.write_str("a tool field")
                    }

                    fn visit_str<E>(self, value: &str) -> Result<Field, E>
                    where
                        E: de::Error,
                    {
                        Ok(match value {
                            "type" => Field::Type,
                            "name" => Field::Name,
                            "description" => Field::Description,
                            "input_schema" => Field::InputSchema,
                            "defer_loading" => Field::DeferLoading,
                            _ => Field::Ignore,
                        })
                    }
                }

                deserializer.deserialize_identifier(FieldVisitor)
            }
        }

        struct ToolVisitor;

        impl<'de> Visitor<'de> for ToolVisitor {
            type Value = MessagesTool;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("an anthropic tool object")
            }

            fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut tool_type: Option<String> = None;
                let mut name: Option<Option<String>> = None;
                let mut description: Option<Option<String>> = None;
                let mut input_schema: Option<serde_json::Value> = None;
                let mut defer_loading: Option<Option<bool>> = None;

                while let Some(key) = map.next_key::<Field>()? {
                    match key {
                        Field::Type => {
                            if tool_type.is_some() {
                                return Err(de::Error::duplicate_field("type"));
                            }
                            tool_type = Some(map.next_value()?);
                        }
                        Field::Name => {
                            if name.is_some() {
                                return Err(de::Error::duplicate_field("name"));
                            }
                            name = Some(map.next_value()?);
                        }
                        Field::Description => {
                            if description.is_some() {
                                return Err(de::Error::duplicate_field("description"));
                            }
                            description = Some(map.next_value()?);
                        }
                        Field::InputSchema => {
                            if input_schema.is_some() {
                                return Err(de::Error::duplicate_field("input_schema"));
                            }
                            input_schema = Some(map.next_value()?);
                        }
                        Field::DeferLoading => {
                            if defer_loading.is_some() {
                                return Err(de::Error::duplicate_field("defer_loading"));
                            }
                            defer_loading = Some(map.next_value()?);
                        }
                        Field::Ignore => {
                            let _ = map.next_value::<IgnoredAny>()?;
                        }
                    }
                }

                if let Some(r#type) = tool_type {
                    return Ok(MessagesTool::Server(MessagesServerTool {
                        r#type,
                        name: name.flatten(),
                    }));
                }
                match name {
                    Some(Some(name)) => Ok(MessagesTool::Client {
                        name,
                        description: description.flatten(),
                        input_schema: input_schema.unwrap_or(serde_json::Value::Null),
                        defer_loading: defer_loading.flatten(),
                    }),
                    Some(None) => Err(de::Error::invalid_type(
                        de::Unexpected::Unit,
                        &"a string",
                    )),
                    None => Err(de::Error::custom("missing field `name`")),
                }
            }
        }

        deserializer.deserialize_map(ToolVisitor)
    }
}

/// A server tool declaration.
#[derive(Debug, Deserialize)]
pub struct MessagesServerTool {
    pub r#type: String,
    pub name: Option<String>,
}

/// The tool choice. Deserialization validates `disable_parallel_tool_use` as a
/// boolean, and conversion ignores it.
#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum MessagesToolChoice {
    Auto {
        disable_parallel_tool_use: Option<bool>,
    },
    /// Converted to the `auto` tool choice, so the model can answer with text or
    /// call tools.
    Any {
        disable_parallel_tool_use: Option<bool>,
    },
    Tool {
        name: String,
        disable_parallel_tool_use: Option<bool>,
    },
    None,
}

/// The `thinking` setting. When present, its `type` decides thinking mode
/// before `output_config.effort` does.
#[derive(Debug, Deserialize)]
pub struct MessagesThinking {
    pub r#type: ThinkingType,
    /// Validated during deserialization and ignored by conversion.
    pub budget_tokens: Option<u64>,
}

#[derive(Debug, Deserialize)]
pub struct MessagesOutputConfig {
    /// Requested reasoning effort. `none` disables thinking unless `thinking`
    /// enables it.
    pub effort: Option<RequestReasoningEffort>,
}
