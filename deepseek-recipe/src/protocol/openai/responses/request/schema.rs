use std::fmt;

use deepseek_recipe_core::multimodal::ImageDetail;
use deepseek_recipe_macros::UntaggedDeserialize;
use serde::de::{self, Deserializer, IgnoredAny, MapAccess, SeqAccess, Unexpected, Visitor};
use serde::{Deserialize, Serialize, Serializer};

pub use crate::protocol::reasoning::RequestReasoningEffort;

/// A Responses request with text and image input and client tools.
///
/// Unknown top-level fields, including `include`, are ignored. Conversion
/// resolves the model version through
/// [`ConversionOptions::model_versions_by_name`]; inference execution, tool
/// execution, server tools, and encrypted reasoning recovery belong to the
/// caller.
///
/// [`ConversionOptions::model_versions_by_name`]:
///     crate::request::ConversionOptions::model_versions_by_name
#[derive(Debug, Deserialize)]
pub struct ResponsesRequest {
    pub model: String,
    pub input: Option<ResponsesInput>,
    pub instructions: Option<String>,
    pub max_output_tokens: Option<u32>,
    pub reasoning: Option<ResponsesReasoningConfig>,
    pub stream: Option<bool>,
    pub temperature: Option<f32>,
    pub text: Option<ResponsesTextConfig>,
    pub tool_choice: Option<ResponsesToolChoice>,
    pub tools: Option<Vec<ResponsesTool>>,
    /// Number of most likely alternatives per output token, in [0, 20]. Any
    /// value enables output token log probabilities.
    pub top_logprobs: Option<u8>,
    pub top_p: Option<f32>,
    /// Ignored by conversion; [`ResponsesRequest::echo`] reports it.
    pub user: Option<String>,
}

#[derive(Debug)]
pub enum ResponsesInput {
    String(String),
    Items(Vec<ResponsesInputItem>),
}

impl<'de> Deserialize<'de> for ResponsesInput {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct InputVisitor;
        impl<'de> Visitor<'de> for InputVisitor {
            type Value = ResponsesInput;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("input should be a string or a list of input items")
            }
            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(ResponsesInput::String(v.to_owned()))
            }
            fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
                Ok(ResponsesInput::String(v))
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut items = Vec::with_capacity(seq.size_hint().unwrap_or(0));
                while let Some(item) = seq.next_element()? {
                    items.push(item);
                }
                Ok(ResponsesInput::Items(items))
            }
        }
        deserializer.deserialize_any(InputVisitor)
    }
}

/// An explicitly typed item, or a message without a `type` field.
#[derive(Debug)]
pub enum ResponsesInputItem {
    Typed(ResponsesTypedInputItem),
    Message(ResponsesInputMessage),
}

impl<'de> Deserialize<'de> for ResponsesInputItem {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        enum Field {
            Type,
            Role,
            Content,
            Arguments,
            CallId,
            Name,
            Namespace,
            Output,
            EncryptedContent,
            Input,
            Execution,
            Tools,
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
                        f.write_str("an input item field")
                    }
                    fn visit_str<E: de::Error>(self, v: &str) -> Result<Field, E> {
                        Ok(match v {
                            "type" => Field::Type,
                            "role" => Field::Role,
                            "content" => Field::Content,
                            "arguments" => Field::Arguments,
                            "call_id" => Field::CallId,
                            "name" => Field::Name,
                            "namespace" => Field::Namespace,
                            "output" => Field::Output,
                            "encrypted_content" => Field::EncryptedContent,
                            "input" => Field::Input,
                            "execution" => Field::Execution,
                            "tools" => Field::Tools,
                            _ => Field::Ignore,
                        })
                    }
                }
                deserializer.deserialize_identifier(FieldVisitor)
            }
        }

        fn is_known_type(t: &str) -> bool {
            matches!(
                t,
                "message"
                    | "function_call"
                    | "function_call_output"
                    | "reasoning"
                    | "custom_tool_call"
                    | "custom_tool_call_output"
                    | "tool_search_call"
                    | "tool_search_output"
                    | "web_search_call"
            )
        }

        struct ItemVisitor;
        impl<'de> Visitor<'de> for ItemVisitor {
            type Value = ResponsesInputItem;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("invalid input item")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut item_type: Option<String> = None;
                let mut unsupported = false;
                let mut role: Option<ResponsesMessageRole> = None;
                let mut msg_content: Option<ResponsesMessageContent> = None;
                let mut reasoning_content: Option<Option<Vec<ResponsesReasoningContent>>> = None;
                let mut raw_content: Option<serde_json::Value> = None;
                let mut fn_arguments: Option<String> = None;
                let mut search_arguments: Option<serde_json::Map<String, serde_json::Value>> = None;
                let mut raw_arguments: Option<serde_json::Value> = None;
                let mut call_id: Option<Option<String>> = None;
                let mut name: Option<String> = None;
                let mut namespace: Option<Option<String>> = None;
                let mut output: Option<Option<ResponsesToolCallOutputContent>> = None;
                let mut encrypted_content: Option<Option<String>> = None;
                let mut input: Option<String> = None;
                let mut execution: Option<Option<ResponsesToolSearchExecution>> = None;
                let mut tools: Option<Vec<ResponsesTool>> = None;

                while let Some(key) = map.next_key::<Field>()? {
                    if unsupported {
                        let _ = map.next_value::<IgnoredAny>()?;
                        continue;
                    }
                    match key {
                        Field::Type => {
                            if item_type.is_some() {
                                return Err(de::Error::duplicate_field("type"));
                            }
                            let t: String = map.next_value()?;
                            if !is_known_type(&t) {
                                unsupported = true;
                            }
                            item_type = Some(t);
                        }
                        Field::Role => {
                            if role.is_some() {
                                return Err(de::Error::duplicate_field("role"));
                            }
                            role = Some(map.next_value()?);
                        }
                        Field::Content => {
                            if msg_content.is_some()
                                || reasoning_content.is_some()
                                || raw_content.is_some()
                            {
                                return Err(de::Error::duplicate_field("content"));
                            }
                            match item_type.as_deref() {
                                Some("reasoning") => reasoning_content = Some(map.next_value()?),
                                Some("message") => msg_content = Some(map.next_value()?),
                                None if role.is_some() => msg_content = Some(map.next_value()?),
                                _ => raw_content = Some(map.next_value()?),
                            }
                        }
                        Field::Arguments => {
                            if fn_arguments.is_some()
                                || search_arguments.is_some()
                                || raw_arguments.is_some()
                            {
                                return Err(de::Error::duplicate_field("arguments"));
                            }
                            match item_type.as_deref() {
                                Some("function_call") => fn_arguments = Some(map.next_value()?),
                                Some("tool_search_call") => {
                                    search_arguments = Some(map.next_value()?)
                                }
                                _ => raw_arguments = Some(map.next_value()?),
                            }
                        }
                        Field::CallId => {
                            if call_id.is_some() {
                                return Err(de::Error::duplicate_field("call_id"));
                            }
                            call_id = Some(map.next_value()?);
                        }
                        Field::Name => {
                            if name.is_some() {
                                return Err(de::Error::duplicate_field("name"));
                            }
                            name = Some(map.next_value()?);
                        }
                        Field::Namespace => {
                            if namespace.is_some() {
                                return Err(de::Error::duplicate_field("namespace"));
                            }
                            namespace = Some(map.next_value()?);
                        }
                        Field::Output => {
                            if output.is_some() {
                                return Err(de::Error::duplicate_field("output"));
                            }
                            output = Some(map.next_value()?);
                        }
                        Field::EncryptedContent => {
                            if encrypted_content.is_some() {
                                return Err(de::Error::duplicate_field("encrypted_content"));
                            }
                            encrypted_content = Some(map.next_value()?);
                        }
                        Field::Input => {
                            if input.is_some() {
                                return Err(de::Error::duplicate_field("input"));
                            }
                            input = Some(map.next_value()?);
                        }
                        Field::Execution => {
                            if execution.is_some() {
                                return Err(de::Error::duplicate_field("execution"));
                            }
                            execution = Some(map.next_value()?);
                        }
                        Field::Tools => {
                            if tools.is_some() {
                                return Err(de::Error::duplicate_field("tools"));
                            }
                            tools = Some(map.next_value()?);
                        }
                        Field::Ignore => {
                            let _ = map.next_value::<IgnoredAny>()?;
                        }
                    }
                }

                if unsupported {
                    return Ok(ResponsesInputItem::Typed(
                        ResponsesTypedInputItem::Unsupported,
                    ));
                }
                let require_call_id = |call_id: Option<Option<String>>| -> Result<String, A::Error> {
                    match call_id {
                        Some(Some(id)) => Ok(id),
                        Some(None) => Err(de::Error::invalid_type(Unexpected::Unit, &"a string")),
                        None => Err(de::Error::missing_field("call_id")),
                    }
                };
                let finish_msg_content = |msg_content: Option<ResponsesMessageContent>,
                                          raw_content: Option<serde_json::Value>|
                    -> Result<ResponsesMessageContent, A::Error> {
                    if let Some(c) = msg_content {
                        Ok(c)
                    } else if let Some(raw) = raw_content {
                        ResponsesMessageContent::deserialize(raw).map_err(de::Error::custom)
                    } else {
                        Err(de::Error::missing_field("content"))
                    }
                };
                match item_type.as_deref() {
                    Some("message") => Ok(ResponsesInputItem::Typed(
                        ResponsesTypedInputItem::Message(ResponsesInputMessage {
                            role: role.ok_or_else(|| de::Error::missing_field("role"))?,
                            content: finish_msg_content(msg_content, raw_content)?,
                        }),
                    )),
                    Some("function_call") => {
                        let arguments = if let Some(a) = fn_arguments {
                            a
                        } else if let Some(raw) = raw_arguments {
                            String::deserialize(raw).map_err(de::Error::custom)?
                        } else {
                            return Err(de::Error::missing_field("arguments"));
                        };
                        Ok(ResponsesInputItem::Typed(
                            ResponsesTypedInputItem::FunctionCall(ResponsesFunctionCall {
                                arguments,
                                call_id: require_call_id(call_id)?,
                                name: name.ok_or_else(|| de::Error::missing_field("name"))?,
                                namespace: namespace.flatten(),
                            }),
                        ))
                    }
                    Some("function_call_output") => {
                        let output = match output {
                            Some(Some(o)) => o,
                            Some(None) => {
                                return Err(de::Error::custom(
                                    "output should be a string or a list of output content parts",
                                ));
                            }
                            None => return Err(de::Error::missing_field("output")),
                        };
                        Ok(ResponsesInputItem::Typed(
                            ResponsesTypedInputItem::FunctionCallOutput(
                                ResponsesFunctionCallOutput {
                                    call_id: call_id.flatten(),
                                    output,
                                },
                            ),
                        ))
                    }
                    Some("reasoning") => {
                        let content = if let Some(c) = reasoning_content {
                            c
                        } else if let Some(raw) = raw_content {
                            Option::<Vec<ResponsesReasoningContent>>::deserialize(raw)
                                .map_err(de::Error::custom)?
                        } else {
                            None
                        };
                        Ok(ResponsesInputItem::Typed(
                            ResponsesTypedInputItem::Reasoning(ResponsesReasoningItem {
                                content,
                                encrypted_content: encrypted_content.flatten(),
                            }),
                        ))
                    }
                    Some("custom_tool_call") => Ok(ResponsesInputItem::Typed(
                        ResponsesTypedInputItem::CustomToolCall(ResponsesCustomToolCall {
                            call_id: require_call_id(call_id)?,
                            name: name.ok_or_else(|| de::Error::missing_field("name"))?,
                            input: input.ok_or_else(|| de::Error::missing_field("input"))?,
                        }),
                    )),
                    Some("custom_tool_call_output") => Ok(ResponsesInputItem::Typed(
                        ResponsesTypedInputItem::CustomToolCallOutput(
                            ResponsesCustomToolCallOutput {
                                call_id: require_call_id(call_id)?,
                                output: output.flatten(),
                            },
                        ),
                    )),
                    Some("tool_search_call") => {
                        let arguments = if let Some(a) = search_arguments {
                            a
                        } else if let Some(raw) = raw_arguments {
                            serde_json::Map::<String, serde_json::Value>::deserialize(raw)
                                .map_err(de::Error::custom)?
                        } else {
                            return Err(de::Error::missing_field("arguments"));
                        };
                        Ok(ResponsesInputItem::Typed(
                            ResponsesTypedInputItem::ToolSearchCall(ResponsesToolSearchCall {
                                call_id: require_call_id(call_id)?,
                                execution: execution.flatten(),
                                arguments,
                            }),
                        ))
                    }
                    Some("tool_search_output") => Ok(ResponsesInputItem::Typed(
                        ResponsesTypedInputItem::ToolSearchOutput(ResponsesToolSearchOutput {
                            call_id: require_call_id(call_id)?,
                            execution: execution.flatten(),
                            tools: tools.ok_or_else(|| de::Error::missing_field("tools"))?,
                        }),
                    )),
                    Some("web_search_call") => Ok(ResponsesInputItem::Typed(
                        ResponsesTypedInputItem::WebSearchCall,
                    )),
                    Some(_) => Ok(ResponsesInputItem::Typed(
                        ResponsesTypedInputItem::Unsupported,
                    )),
                    None => {
                        if let Some(role) = role {
                            Ok(ResponsesInputItem::Message(ResponsesInputMessage {
                                role,
                                content: finish_msg_content(msg_content, raw_content)?,
                            }))
                        } else {
                            Err(de::Error::custom("invalid input item"))
                        }
                    }
                }
            }
        }

        deserializer.deserialize_map(ItemVisitor)
    }
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResponsesTypedInputItem {
    Message(ResponsesInputMessage),
    FunctionCall(ResponsesFunctionCall),
    FunctionCallOutput(ResponsesFunctionCallOutput),
    Reasoning(ResponsesReasoningItem),
    CustomToolCall(ResponsesCustomToolCall),
    CustomToolCallOutput(ResponsesCustomToolCallOutput),
    ToolSearchCall(ResponsesToolSearchCall),
    ToolSearchOutput(ResponsesToolSearchOutput),
    /// A historical web search call. Conversion drops it and rejects the
    /// request when an earlier tool call has no output before it.
    WebSearchCall,
    /// Other unsupported item types are ignored.
    #[serde(other)]
    Unsupported,
}

#[derive(Debug, Deserialize)]
pub struct ResponsesInputMessage {
    pub role: ResponsesMessageRole,
    pub content: ResponsesMessageContent,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResponsesMessageRole {
    User,
    Assistant,
    System,
    Developer,
}

#[derive(Debug)]
pub enum ResponsesMessageContent {
    String(String),
    List(Vec<ResponsesContentBlock>),
}

impl<'de> Deserialize<'de> for ResponsesMessageContent {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct ContentVisitor;
        impl<'de> Visitor<'de> for ContentVisitor {
            type Value = ResponsesMessageContent;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("content should be a string or a list of content blocks")
            }
            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(ResponsesMessageContent::String(v.to_owned()))
            }
            fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
                Ok(ResponsesMessageContent::String(v))
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut blocks = Vec::with_capacity(seq.size_hint().unwrap_or(0));
                while let Some(block) = seq.next_element()? {
                    blocks.push(block);
                }
                Ok(ResponsesMessageContent::List(blocks))
            }
        }
        deserializer.deserialize_any(ContentVisitor)
    }
}

#[derive(Debug)]
pub enum ResponsesContentBlock {
    InputText {
        text: String,
    },
    OutputText {
        text: String,
    },
    InputImage(ResponsesInputImage),
    /// Conversion writes the unsupported-document text in place of a
    /// document. Every field is ignored.
    InputFile {},
}

impl<'de> Deserialize<'de> for ResponsesContentBlock {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        enum Field {
            Type,
            Text,
            ImageUrl,
            Detail,
            FileId,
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
                            "image_url" => Field::ImageUrl,
                            "detail" => Field::Detail,
                            "file_id" => Field::FileId,
                            _ => Field::Ignore,
                        })
                    }
                }
                deserializer.deserialize_identifier(FieldVisitor)
            }
        }
        struct BlockVisitor;
        impl<'de> Visitor<'de> for BlockVisitor {
            type Value = ResponsesContentBlock;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a content block object")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut block_type: Option<String> = None;
                let mut text: Option<String> = None;
                let mut image_url: Option<Option<String>> = None;
                let mut detail: Option<Option<ImageDetail>> = None;
                let mut file_id: Option<Option<String>> = None;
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
                        Field::Detail => {
                            if detail.is_some() {
                                return Err(de::Error::duplicate_field("detail"));
                            }
                            detail = Some(map.next_value()?);
                        }
                        Field::FileId => {
                            if file_id.is_some() {
                                return Err(de::Error::duplicate_field("file_id"));
                            }
                            file_id = Some(map.next_value()?);
                        }
                        Field::Ignore => {
                            let _ = map.next_value::<IgnoredAny>()?;
                        }
                    }
                }
                let block_type = block_type.ok_or_else(|| de::Error::missing_field("type"))?;
                match block_type.as_str() {
                    "input_text" => Ok(ResponsesContentBlock::InputText {
                        text: text.ok_or_else(|| de::Error::missing_field("text"))?,
                    }),
                    "output_text" => Ok(ResponsesContentBlock::OutputText {
                        text: text.ok_or_else(|| de::Error::missing_field("text"))?,
                    }),
                    "input_image" => Ok(ResponsesContentBlock::InputImage(ResponsesInputImage {
                        image_url: image_url.flatten(),
                        detail: detail.flatten(),
                        file_id: file_id.flatten(),
                    })),
                    "input_file" => Ok(ResponsesContentBlock::InputFile {}),
                    other => Err(de::Error::unknown_variant(
                        other,
                        &["input_text", "output_text", "input_image", "input_file"],
                    )),
                }
            }
        }
        deserializer.deserialize_map(BlockVisitor)
    }
}

/// One image referenced by URL or by a file identifier. A file identifier
/// requires a file service and is rejected during conversion.
#[derive(Debug, Deserialize)]
pub struct ResponsesInputImage {
    /// HTTP URL or base64 data URL. An empty string is treated as absent, and a
    /// value that does not start with `http` is a data URL, which user,
    /// developer, and tool content require to carry a `base64` body.
    pub image_url: Option<String>,
    #[serde(default)]
    pub detail: Option<ImageDetail>,
    pub file_id: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct ResponsesFunctionCall {
    pub arguments: String,
    pub call_id: String,
    pub name: String,
    pub namespace: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct ResponsesFunctionCallOutput {
    /// The answered call. An output without a call ID becomes a tool result
    /// that answers no call.
    pub call_id: Option<String>,
    pub output: ResponsesToolCallOutputContent,
}

#[derive(Debug)]
pub enum ResponsesToolCallOutputContent {
    String(String),
    List(Vec<ResponsesToolCallOutputItem>),
}

impl<'de> Deserialize<'de> for ResponsesToolCallOutputContent {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct OutputVisitor;
        impl<'de> Visitor<'de> for OutputVisitor {
            type Value = ResponsesToolCallOutputContent;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("output should be a string or a list of output content parts")
            }
            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(ResponsesToolCallOutputContent::String(v.to_owned()))
            }
            fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
                Ok(ResponsesToolCallOutputContent::String(v))
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut items = Vec::with_capacity(seq.size_hint().unwrap_or(0));
                while let Some(item) = seq.next_element()? {
                    items.push(item);
                }
                Ok(ResponsesToolCallOutputContent::List(items))
            }
        }
        deserializer.deserialize_any(OutputVisitor)
    }
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResponsesToolCallOutputItem {
    InputText {
        text: String,
    },
    InputImage(ResponsesInputImage),
    /// Conversion writes the unsupported-document text in place of a
    /// document. Every field is ignored.
    InputFile {},
}

/// A historical reasoning item. Conversion joins the `text` of its `content`
/// entries with newlines into the reasoning content of an assistant message;
/// `summary` and other unlisted fields are ignored.
#[derive(Debug, Deserialize)]
pub struct ResponsesReasoningItem {
    pub content: Option<Vec<ResponsesReasoningContent>>,
    /// Validated during deserialization and ignored by conversion.
    pub encrypted_content: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct ResponsesReasoningContent {
    pub text: String,
}

#[derive(Debug, Deserialize)]
pub struct ResponsesCustomToolCall {
    pub call_id: String,
    pub name: String,
    pub input: String,
}

#[derive(Debug, Deserialize)]
pub struct ResponsesCustomToolCallOutput {
    pub call_id: String,
    pub output: Option<ResponsesToolCallOutputContent>,
}

#[derive(Debug, Deserialize)]
pub struct ResponsesToolSearchCall {
    pub call_id: String,
    pub execution: Option<ResponsesToolSearchExecution>,
    pub arguments: serde_json::Map<String, serde_json::Value>,
}

#[derive(Debug, Deserialize)]
pub struct ResponsesToolSearchOutput {
    pub call_id: String,
    pub execution: Option<ResponsesToolSearchExecution>,
    pub tools: Vec<ResponsesTool>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ResponsesToolSearchExecution {
    Client,
    Server,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct ResponsesReasoningConfig {
    /// Requested reasoning effort. `none` disables thinking.
    pub effort: Option<RequestReasoningEffort>,
    /// The requested reasoning summary. Ignored by conversion;
    /// [`ResponsesRequest::echo`] reports it.
    pub summary: Option<ResponsesReasoningSummary>,
    /// Another field for the requested reasoning summary. Ignored by
    /// conversion; [`ResponsesRequest::echo`] reports it as `summary` when
    /// `summary` is absent.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub generate_summary: Option<ResponsesReasoningSummary>,
}

#[derive(Debug, Clone, Copy, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ResponsesReasoningSummary {
    Auto,
    Concise,
    Detailed,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct ResponsesTextConfig {
    #[serde(default)]
    pub format: ResponsesTextFormat,
    /// The requested verbosity. Ignored by conversion;
    /// [`ResponsesRequest::echo`] reports it in `text`.
    pub verbosity: Option<ResponsesVerbosity>,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResponsesTextFormat {
    #[default]
    Text,
    /// A JSON Schema rendered into the prompt as written. With `strict: true`,
    /// conversion also checks the schema with the normalization of strict tool
    /// parameters and rejects it on failure. `name` and `description` are
    /// ignored.
    JsonSchema {
        name: String,
        schema: serde_json::Value,
        description: Option<String>,
        strict: Option<bool>,
    },
    JsonObject,
}

#[derive(Debug, Clone, Copy, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ResponsesVerbosity {
    Low,
    Medium,
    High,
}

/// A tool declaration. Serialization writes the fields that responses report.
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResponsesTool {
    Function(ResponsesFunctionTool),
    /// The hosted web search tool; dropped or rejected per
    /// [`crate::request::ConversionOptions::responses_web_search`].
    WebSearch(ResponsesWebSearchTool),
    #[serde(rename = "web_search_2025_08_26")]
    WebSearch20250826(ResponsesWebSearchTool),
    Namespace {
        name: String,
        description: Option<String>,
        tools: Vec<ResponsesNamespaceTool>,
    },
    /// A custom tool. Conversion accepts only `apply_patch`, which it converts
    /// to a function tool, and rejects any other custom tool name.
    Custom {
        name: String,
    },
    ToolSearch {
        execution: Option<ResponsesToolSearchExecution>,
        description: Option<String>,
        parameters: Option<serde_json::Value>,
    },
    /// Other tool types are ignored. Serializing this variant fails, so
    /// [`ResponsesRequest::echo`] omits it.
    #[serde(skip_serializing)]
    Unsupported,
}

impl<'de> Deserialize<'de> for ResponsesTool {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        enum Field {
            Type,
            Name,
            Description,
            Parameters,
            Strict,
            SearchContextSize,
            UserLocation,
            Tools,
            Execution,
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
                        f.write_str("a responses tool field")
                    }
                    fn visit_str<E: de::Error>(self, v: &str) -> Result<Field, E> {
                        Ok(match v {
                            "type" => Field::Type,
                            "name" => Field::Name,
                            "description" => Field::Description,
                            "parameters" => Field::Parameters,
                            "strict" => Field::Strict,
                            "search_context_size" => Field::SearchContextSize,
                            "user_location" => Field::UserLocation,
                            "tools" => Field::Tools,
                            "execution" => Field::Execution,
                            _ => Field::Ignore,
                        })
                    }
                }
                deserializer.deserialize_identifier(FieldVisitor)
            }
        }
        fn is_known_tool_type(t: &str) -> bool {
            matches!(
                t,
                "function"
                    | "web_search"
                    | "web_search_2025_08_26"
                    | "namespace"
                    | "custom"
                    | "tool_search"
            )
        }
        struct ToolVisitor;
        impl<'de> Visitor<'de> for ToolVisitor {
            type Value = ResponsesTool;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a responses tool object")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut tool_type: Option<String> = None;
                let mut unsupported = false;
                let mut name: Option<String> = None;
                let mut description: Option<Option<String>> = None;
                let mut parameters: Option<Option<serde_json::Value>> = None;
                let mut strict: Option<Option<bool>> = None;
                let mut search_context_size: Option<Option<ResponsesSearchContextSize>> = None;
                let mut user_location: Option<Option<ResponsesUserLocation>> = None;
                let mut tools: Option<Vec<ResponsesNamespaceTool>> = None;
                let mut execution: Option<Option<ResponsesToolSearchExecution>> = None;

                while let Some(key) = map.next_key::<Field>()? {
                    if unsupported {
                        let _ = map.next_value::<IgnoredAny>()?;
                        continue;
                    }
                    match key {
                        Field::Type => {
                            if tool_type.is_some() {
                                return Err(de::Error::duplicate_field("type"));
                            }
                            let t: String = map.next_value()?;
                            if !is_known_tool_type(&t) {
                                unsupported = true;
                            }
                            tool_type = Some(t);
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
                        Field::Parameters => {
                            if parameters.is_some() {
                                return Err(de::Error::duplicate_field("parameters"));
                            }
                            parameters = Some(map.next_value()?);
                        }
                        Field::Strict => {
                            if strict.is_some() {
                                return Err(de::Error::duplicate_field("strict"));
                            }
                            strict = Some(map.next_value()?);
                        }
                        Field::SearchContextSize => {
                            if search_context_size.is_some() {
                                return Err(de::Error::duplicate_field("search_context_size"));
                            }
                            search_context_size = Some(map.next_value()?);
                        }
                        Field::UserLocation => {
                            if user_location.is_some() {
                                return Err(de::Error::duplicate_field("user_location"));
                            }
                            user_location = Some(map.next_value()?);
                        }
                        Field::Tools => {
                            if tools.is_some() {
                                return Err(de::Error::duplicate_field("tools"));
                            }
                            tools = Some(map.next_value()?);
                        }
                        Field::Execution => {
                            if execution.is_some() {
                                return Err(de::Error::duplicate_field("execution"));
                            }
                            execution = Some(map.next_value()?);
                        }
                        Field::Ignore => {
                            let _ = map.next_value::<IgnoredAny>()?;
                        }
                    }
                }

                if unsupported {
                    return Ok(ResponsesTool::Unsupported);
                }
                let tool_type = tool_type.ok_or_else(|| de::Error::missing_field("type"))?;
                match tool_type.as_str() {
                    "function" => Ok(ResponsesTool::Function(ResponsesFunctionTool {
                        name: name.ok_or_else(|| de::Error::missing_field("name"))?,
                        description: description.flatten(),
                        parameters: parameters.flatten(),
                        strict: strict.flatten(),
                    })),
                    "web_search" => Ok(ResponsesTool::WebSearch(ResponsesWebSearchTool {
                        search_context_size: search_context_size.flatten(),
                        user_location: user_location.flatten(),
                    })),
                    "web_search_2025_08_26" => {
                        Ok(ResponsesTool::WebSearch20250826(ResponsesWebSearchTool {
                            search_context_size: search_context_size.flatten(),
                            user_location: user_location.flatten(),
                        }))
                    }
                    "namespace" => Ok(ResponsesTool::Namespace {
                        name: name.ok_or_else(|| de::Error::missing_field("name"))?,
                        description: description.flatten(),
                        tools: tools.ok_or_else(|| de::Error::missing_field("tools"))?,
                    }),
                    "custom" => Ok(ResponsesTool::Custom {
                        name: name.ok_or_else(|| de::Error::missing_field("name"))?,
                    }),
                    "tool_search" => Ok(ResponsesTool::ToolSearch {
                        execution: execution.flatten(),
                        description: description.flatten(),
                        parameters: parameters.flatten(),
                    }),
                    _ => Ok(ResponsesTool::Unsupported),
                }
            }
        }
        deserializer.deserialize_map(ToolVisitor)
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ResponsesWebSearchTool {
    pub search_context_size: Option<ResponsesSearchContextSize>,
    pub user_location: Option<ResponsesUserLocation>,
}

#[derive(Debug, Clone, Copy, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ResponsesSearchContextSize {
    Low,
    Medium,
    High,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ResponsesUserLocation {
    pub city: Option<String>,
    pub country: Option<String>,
    pub region: Option<String>,
    pub timezone: Option<String>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ResponsesFunctionTool {
    pub name: String,
    pub description: Option<String>,
    pub parameters: Option<serde_json::Value>,
    /// With `true`, conversion normalizes [`parameters`](Self::parameters) as
    /// strict tool parameters. Conversion passes the flag through in the tool
    /// definition; enforcement during inference belongs to the caller.
    pub strict: Option<bool>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResponsesNamespaceTool {
    Function(ResponsesFunctionTool),
    /// Custom tools inside a namespace are rejected during conversion.
    Custom {
        name: String,
    },
}

#[derive(Debug, Clone, Default, UntaggedDeserialize)]
#[untagged_deserialize(
    error = "expected one of `none`, `auto`, `required` or a tool choice object"
)]
pub enum ResponsesToolChoice {
    #[untagged_deserialize(value = "none")]
    None,
    #[default]
    #[untagged_deserialize(value = "auto")]
    Auto,
    #[untagged_deserialize(value = "required")]
    Required,
    #[untagged_deserialize(field = "type")]
    Named(ResponsesNamedToolChoice),
}

impl Serialize for ResponsesToolChoice {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::None => serializer.serialize_str("none"),
            Self::Auto => serializer.serialize_str("auto"),
            Self::Required => serializer.serialize_str("required"),
            Self::Named(named) => named.serialize(serializer),
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResponsesNamedToolChoice {
    Function {
        name: String,
    },
    WebSearch,
    #[serde(rename = "web_search_2025_08_26")]
    WebSearch20250826,
    Custom {
        name: String,
    },
}
