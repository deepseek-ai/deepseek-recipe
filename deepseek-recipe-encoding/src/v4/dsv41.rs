//! The DeepSeek V4.1 prompt encoding, [`DeepseekV41Encoding`].

use deepseek_recipe_core::conversation::{Conversation, ReasoningEffort, ResponseFormat};
use deepseek_recipe_core::json::stringify_python_style;
use deepseek_recipe_core::messages::{InputMessage, ToolCall};
use deepseek_recipe_core::prompt::Prompt;
use deepseek_recipe_core::special_tokens::{SpecialToken, SpecialTokens};
use deepseek_recipe_core::tools::{ToolChoice, ToolDefinition};

use super::{
    EncodingComponents, estimate_prompt_capacity, into_rendered_prompt, is_prefix_continuation_msg,
    parse_tool_call_arguments, push_image_sources, push_tool_call_instructions,
    renders_tool_prompt, tool_definition_json,
};
use crate::{EncodingError, PromptEncoding, RenderedPrompt, TokenizerEncoder};

const TOOL_CALLS_BLOCK_NAME: &str = " calls";
const TOOL_CALL_TAG_NAME: &str = " invoke";
const TOOL_PARAMETER_TAG_NAME: &str = " parameter";

fn push_reasoning_effort(prompt: &mut Prompt, effort: Option<ReasoningEffort>) {
    let effort_score = match effort {
        Some(ReasoningEffort::Low) => "50",
        None | Some(ReasoningEffort::High) | Some(ReasoningEffort::Xhigh) => "75",
        Some(ReasoningEffort::Max) => "100",
    };
    prompt.push_plain("Reasoning Effort: ");
    prompt.push_plain(effort_score);
    prompt.push_plain(
        " (range 1-100, the higher the value, the more thorough the reasoning)\n\n",
    );
}

fn push_response_format(prompt: &mut Prompt, response_format: &ResponseFormat) {
    let schema = match response_format {
        ResponseFormat::Text | ResponseFormat::Regex(_) => return,
        ResponseFormat::JsonObject => {
            stringify_python_style(&serde_json::json!({"type": "json_object"}))
        }
        ResponseFormat::JsonSchema(schema) => stringify_python_style(schema),
    };
    prompt.push_plain(
        "\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n",
    );
    prompt.push_plain(schema);
}

/// The DeepSeek V4.1 prompt encoding: prompt rendering and, with an attached
/// tokenizer, token encoding.
///
/// Rendering appends the tool prompt and the response format to the first
/// system message, after inserting an empty system message at the start when
/// the conversation does not start with one.
#[derive(Clone)]
pub struct DeepseekV41Encoding {
    components: EncodingComponents,
}

impl DeepseekV41Encoding {
    /// Create a prompt encoding with the default special tokens and no
    /// attached tokenizer.
    ///
    /// Token encoding requires a tokenizer, attached with
    /// [`Self::with_tokenizer`].
    pub fn new() -> Self {
        Self {
            components: EncodingComponents::new(),
        }
    }

    /// Attach the tokenizer that [`PromptEncoding::encode`] uses.
    pub fn with_tokenizer(self, tokenizer: impl TokenizerEncoder + 'static) -> Self {
        Self {
            components: self.components.with_tokenizer(tokenizer),
        }
    }

    /// Replace the special token mapping used by prompt rendering.
    pub fn with_special_tokens(self, tokens: impl SpecialTokens + 'static) -> Self {
        Self {
            components: self.components.with_special_tokens(tokens),
        }
    }

    /// Append the tool prompt directly into `prompt`. Tool schemas are plain text.
    fn push_tool_prompt(&self, prompt: &mut Prompt, tools: &[ToolDefinition]) {
        push_tool_call_instructions(
            prompt,
            self.components.special_tokens.as_ref(),
            TOOL_CALLS_BLOCK_NAME,
            TOOL_CALL_TAG_NAME,
            TOOL_PARAMETER_TAG_NAME,
        );
        let mut first = true;
        for tool in tools.iter().filter(|tool| !tool.defer_loading) {
            if !first {
                prompt.push_plain("\n");
            }
            first = false;
            prompt.push_plain(stringify_python_style(&tool_definition_json(tool)));
        }
        prompt.push_plain(
            "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n",
        );
    }

    /// Append the DSML tool-call block of `tool_calls` directly into `prompt`.
    fn push_tool_calls(&self, prompt: &mut Prompt, tool_calls: &[ToolCall]) {
        let dsml = self.components.token(SpecialToken::Dsml);
        prompt.push_plain("\n\n<");
        prompt.push_special(dsml);
        prompt.push_plain(TOOL_CALLS_BLOCK_NAME);
        prompt.push_plain(">\n");
        for (index, tool_call) in tool_calls.iter().enumerate() {
            if index > 0 {
                prompt.push_plain("\n");
            }
            prompt.push_plain("<");
            prompt.push_special(dsml);
            prompt.push_plain(TOOL_CALL_TAG_NAME);
            prompt.push_plain(" name=\"");
            prompt.push_plain(&tool_call.name);
            prompt.push_plain("\">\n");
            for (argument_index, (key, value)) in
                parse_tool_call_arguments(tool_call).iter().enumerate()
            {
                if argument_index > 0 {
                    prompt.push_plain("\n");
                }
                prompt.push_plain("<");
                prompt.push_special(dsml);
                prompt.push_plain(TOOL_PARAMETER_TAG_NAME);
                prompt.push_plain(" name=\"");
                prompt.push_plain(key);
                if let Some(value) = value.as_str() {
                    prompt.push_plain("\" string=\"true\">");
                    prompt.push_plain(value);
                } else {
                    prompt.push_plain("\" string=\"false\">");
                    prompt.push_plain(stringify_python_style(value));
                }
                prompt.push_plain("</");
                prompt.push_special(dsml);
                prompt.push_plain(TOOL_PARAMETER_TAG_NAME);
                prompt.push_plain(">");
            }
            prompt.push_plain("\n</");
            prompt.push_special(dsml);
            prompt.push_plain(TOOL_CALL_TAG_NAME);
            prompt.push_plain(">");
        }
        prompt.push_plain("\n</");
        prompt.push_special(dsml);
        prompt.push_plain(TOOL_CALLS_BLOCK_NAME);
        prompt.push_plain(">");
    }

    /// Append one message directly into `prompt`.
    ///
    /// In thinking mode, rendering writes the system token and the reasoning
    /// effort prompt before the first message; outside thinking mode, it
    /// writes the system token only before a first message that is a system
    /// message. In thinking mode, an assistant message after the first message
    /// renders its reasoning content when `drop_thinking` is unset or the
    /// message has `prefix` set; absent reasoning content renders as an empty
    /// reasoning block. A message with `prefix` set has no end-of-sentence
    /// token, and its reasoning block has no thinking end token when the
    /// message has no content and no tool calls.
    #[allow(clippy::too_many_arguments)]
    fn push_message(
        &self,
        prompt: &mut Prompt,
        index: usize,
        message: &InputMessage,
        previous: Option<&InputMessage>,
        conversation: &Conversation,
        renders_tool_prompt: bool,
        attach_system_extras: bool,
        drop_thinking: bool,
    ) {
        let thinking_mode = conversation.thinking_mode;
        if index == 0 && (thinking_mode || matches!(message, InputMessage::System { .. })) {
            self.components.push_special(prompt, SpecialToken::System);
        }
        if index == 0 && thinking_mode {
            push_reasoning_effort(prompt, conversation.reasoning_effort);
        }
        let push_user_or_separator = |prompt: &mut Prompt| {
            if matches!(
                previous,
                Some(InputMessage::User { .. } | InputMessage::Tool { .. })
            ) {
                prompt.push_plain("\n\n");
            } else {
                self.components.push_special(prompt, SpecialToken::User);
            }
        };
        match message {
            InputMessage::System { content, tools, .. } => {
                if index > 0 {
                    self.components.push_special(prompt, SpecialToken::System);
                }
                *prompt += content;
                if attach_system_extras {
                    if renders_tool_prompt {
                        prompt.push_plain("\n\n");
                        self.push_tool_prompt(prompt, &conversation.tools);
                    }
                    push_response_format(prompt, &conversation.response_format);
                }
                if let Some(tools) = tools.as_ref().filter(|tools| !tools.is_empty()) {
                    prompt.push_plain("\n\n### Updated Tool Schemas\n\n");
                    for (tool_index, tool) in tools.iter().enumerate() {
                        if tool_index > 0 {
                            prompt.push_plain("\n");
                        }
                        prompt.push_plain(stringify_python_style(&tool_definition_json(tool)));
                    }
                }
            }
            InputMessage::User { content, .. } => {
                push_user_or_separator(prompt);
                *prompt += content;
            }
            InputMessage::LatestReminder { content } => {
                self.components
                    .push_special(prompt, SpecialToken::LatestReminder);
                prompt.push_plain(content);
            }
            InputMessage::Tool { content, .. } => {
                push_user_or_separator(prompt);
                prompt.push_plain("<tool_result>");
                *prompt += content;
                prompt.push_plain("</tool_result>");
            }
            InputMessage::Assistant {
                content,
                reasoning_content,
                tool_calls,
                prefix,
            } => {
                let has_tool_calls = tool_calls.as_deref().is_some_and(|calls| !calls.is_empty());
                let renders_reasoning = thinking_mode && index > 0 && (!drop_thinking || *prefix);
                let emits_thinking_end =
                    renders_reasoning && !(*prefix && content.is_empty() && !has_tool_calls);
                let reasoning_block_non_empty = renders_reasoning
                    && (reasoning_content
                        .as_deref()
                        .is_some_and(|text| !text.is_empty())
                        || (emits_thinking_end
                            && !self
                                .components
                                .token(SpecialToken::ThinkingEnd)
                                .is_empty()));
                let thinking_marker =
                    if reasoning_block_non_empty || (renders_reasoning && *prefix) {
                        SpecialToken::ThinkingStart
                    } else {
                        SpecialToken::ThinkingEnd
                    };
                self.components
                    .push_special(prompt, SpecialToken::Assistant);
                self.components.push_special(prompt, thinking_marker);
                if renders_reasoning {
                    if let Some(reasoning_content) = reasoning_content {
                        self.components
                            .push_assistant_content(prompt, reasoning_content);
                    }
                    if emits_thinking_end {
                        self.components
                            .push_special(prompt, SpecialToken::ThinkingEnd);
                    }
                }
                self.components.push_assistant_content(prompt, content);
                if let Some(tool_calls) = tool_calls.as_deref().filter(|calls| !calls.is_empty()) {
                    self.push_tool_calls(prompt, tool_calls);
                }
                if !*prefix {
                    self.components.push_special(prompt, SpecialToken::Eos);
                }
            }
        }
    }
}

impl Default for DeepseekV41Encoding {
    fn default() -> Self {
        Self::new()
    }
}

impl PromptEncoding for DeepseekV41Encoding {
    fn encode(&self, conversation: &Conversation) -> Result<Vec<u32>, EncodingError> {
        self.components
            .encode(&self.render_conversation(conversation))
    }

    fn render_conversation(&self, conversation: &Conversation) -> RenderedPrompt {
        let order = normalize_message_order(&conversation.messages);
        let renders_tool_prompt = renders_tool_prompt(conversation);
        let has_response_format = matches!(
            conversation.response_format,
            ResponseFormat::JsonObject | ResponseFormat::JsonSchema(_)
        );
        let appends_system_extras = renders_tool_prompt || has_response_format;
        let has_synthetic_system = appends_system_extras
            && !order
                .first()
                .is_some_and(|&idx| matches!(conversation.messages[idx], InputMessage::System { .. }));
        // Earlier reasoning content is rendered only with the tool prompt.
        let drop_thinking = !renders_tool_prompt;

        let (text_cap, special_cap) = estimate_prompt_capacity(conversation, renders_tool_prompt);
        let mut prompt = Prompt::with_capacity(text_cap, special_cap);
        self.components.push_special(&mut prompt, SpecialToken::Bos);

        if has_synthetic_system {
            self.components
                .push_special(&mut prompt, SpecialToken::System);
            if conversation.thinking_mode {
                push_reasoning_effort(&mut prompt, conversation.reasoning_effort);
            }
            if renders_tool_prompt {
                prompt.push_plain("\n\n");
                self.push_tool_prompt(&mut prompt, &conversation.tools);
            }
            push_response_format(&mut prompt, &conversation.response_format);
        }

        let mut image_sources = Vec::new();
        for (pos, &msg_idx) in order.iter().enumerate() {
            let message = &conversation.messages[msg_idx];
            let previous = if pos > 0 {
                Some(&conversation.messages[order[pos - 1]])
            } else {
                None
            };
            push_image_sources(&mut image_sources, message);
            let effective_index = pos + usize::from(has_synthetic_system);
            let attach_system_extras = appends_system_extras && !has_synthetic_system && pos == 0;
            self.push_message(
                &mut prompt,
                effective_index,
                message,
                previous,
                conversation,
                renders_tool_prompt,
                attach_system_extras,
                drop_thinking,
            );
        }
        let last_message = order.last().map(|&idx| &conversation.messages[idx]);
        if !is_prefix_continuation_msg(last_message) {
            self.components
                .push_special(&mut prompt, SpecialToken::Assistant);
            self.components.push_special(
                &mut prompt,
                if conversation.thinking_mode {
                    SpecialToken::ThinkingStart
                } else {
                    SpecialToken::ThinkingEnd
                },
            );
        }
        if conversation.tool_choice == ToolChoice::Required && renders_tool_prompt {
            prompt.push_plain("\n\n<");
            self.components.push_special(&mut prompt, SpecialToken::Dsml);
            prompt.push_plain(TOOL_CALLS_BLOCK_NAME);
            prompt.push_plain(">\n");
        }
        into_rendered_prompt(prompt, image_sources)
    }
}

/// Compute the normalized rendering order of `messages` as indices without
/// cloning any [`InputMessage`].
///
/// A latest reminder that directly follows another latest reminder is dropped,
/// and tool results with an ID that follow an assistant message with tool calls
/// are sorted by the order of its calls. Consecutive user messages keep their
/// separate indices because rendering already joins adjacent user/tool
/// messages with a blank line.
fn normalize_message_order(messages: &[InputMessage]) -> Vec<usize> {
    let mut order = Vec::with_capacity(messages.len());
    for (idx, message) in messages.iter().enumerate() {
        if matches!(message, InputMessage::LatestReminder { .. })
            && order
                .last()
                .is_some_and(|&prev| matches!(messages[prev], InputMessage::LatestReminder { .. }))
        {
            continue;
        }
        order.push(idx);
    }
    sort_tool_results_by_call_order(&mut order, messages);
    order
}

/// Sort the tool results with call IDs in each run of user and tool messages
/// by the order of the calls of the preceding assistant message with tool
/// calls.
///
/// The sorted results occupy the positions of the results with call IDs, and
/// other messages keep their positions. A result whose ID matches no call
/// sorts as the first call.
fn sort_tool_results_by_call_order(order: &mut [usize], messages: &[InputMessage]) {
    let mut call_ids_in_order: &[ToolCall] = &[];
    let mut index = 0;
    while index < order.len() {
        match &messages[order[index]] {
            InputMessage::Assistant {
                tool_calls: Some(tool_calls),
                ..
            } if !tool_calls.is_empty() => {
                call_ids_in_order = tool_calls.as_slice();
                index += 1;
            }
            InputMessage::User { .. } | InputMessage::Tool { .. } => {
                let start = index;
                while index < order.len()
                    && matches!(
                        messages[order[index]],
                        InputMessage::User { .. } | InputMessage::Tool { .. }
                    )
                {
                    index += 1;
                }
                if !call_ids_in_order.is_empty() {
                    let tool_result_positions: Vec<usize> = (start..index)
                        .filter(|&pos| {
                            matches!(
                                messages[order[pos]],
                                InputMessage::Tool {
                                    tool_call_id: Some(_),
                                    ..
                                }
                            )
                        })
                        .collect();
                    if tool_result_positions.len() > 1 {
                        let mut tool_indices: Vec<usize> = tool_result_positions
                            .iter()
                            .map(|&pos| order[pos])
                            .collect();
                        // A result whose ID matches no call sorts first.
                        tool_indices.sort_by_key(|&msg_idx| match &messages[msg_idx] {
                            InputMessage::Tool { tool_call_id, .. } => call_ids_in_order
                                .iter()
                                .position(|tc| Some(&tc.id) == tool_call_id.as_ref())
                                .unwrap_or(0),
                            _ => 0,
                        });
                        for (&pos, msg_idx) in tool_result_positions.iter().zip(tool_indices) {
                            order[pos] = msg_idx;
                        }
                    }
                }
            }
            _ => index += 1,
        }
    }
}
