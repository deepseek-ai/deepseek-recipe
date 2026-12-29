//! The DeepSeek V4 prompt encoding, [`DeepseekV4Encoding`].

use deepseek_recipe_core::conversation::{Conversation, ReasoningEffort, ResponseFormat};
use deepseek_recipe_core::json::stringify_spaced;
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

const REASONING_EFFORT_HIGH: &str = r"Reasoning Effort: Absolute maximum with no shortcuts permitted.
You MUST be very thorough in your thinking and comprehensively decompose the problem to resolve the root cause, rigorously stress-testing your logic against all potential paths, edge cases, and adversarial scenarios.
Explicitly write out your entire deliberation process, documenting every intermediate step, considered alternative, and rejected hypothesis to ensure absolutely no assumption is left unchecked.

";
const REASONING_EFFORT_MAX: &str = r"Reasoning Effort: Beyond maximum — exhaustive, relentless, and uncompromising.
You MUST reason with the utmost depth and rigor, leaving absolutely nothing to chance: exhaustively decompose the problem into its most fundamental components, trace every causal chain to its root, and resolve the underlying cause rather than any surface symptom.
Do not stop reasoning until you have independently verified the solution from multiple angles and are certain that no assumption remains unchecked and no error remains undiscovered.

";

const JSON_OBJECT_SYSTEM_PROMPT: &str = "You are a helpful assistant designed to output JSON.\n## Response Format:\n\nReply with JSON object ONLY.";

/// The DeepSeek V4 prompt encoding: prompt rendering and, with an attached
/// tokenizer, token encoding.
///
/// Rendering writes the non-empty system messages, in their original order,
/// after the BOS token and any reasoning effort prompt, separated by blank
/// lines and without a system token. The tool prompt and the response format
/// follow them as additional system messages.
#[derive(Clone)]
pub struct DeepseekV4Encoding {
    components: EncodingComponents,
}

impl DeepseekV4Encoding {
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
            "tool_calls",
            "invoke",
            "parameter",
        );
        for tool in tools.iter().filter(|tool| !tool.defer_loading) {
            prompt.push_plain(stringify_spaced(&tool_definition_json(tool)));
            prompt.push_plain("\n");
        }
        prompt.push_plain(
            "\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n",
        );
    }

    /// Append the DSML tool-call block of `tool_calls` (sorted by ID) directly
    /// into `prompt`.
    fn push_tool_calls(&self, prompt: &mut Prompt, tool_calls: &[ToolCall]) {
        let dsml = self.components.token(SpecialToken::Dsml);
        prompt.push_plain("\n\n<");
        prompt.push_special(dsml);
        prompt.push_plain("tool_calls>\n");
        let push_one = |prompt: &mut Prompt, tool_call: &ToolCall| {
            prompt.push_plain("<");
            prompt.push_special(dsml);
            prompt.push_plain("invoke name=\"");
            prompt.push_plain(&tool_call.name);
            prompt.push_plain("\">\n");
            for (key, value) in &parse_tool_call_arguments(tool_call) {
                prompt.push_plain("<");
                prompt.push_special(dsml);
                prompt.push_plain("parameter name=\"");
                prompt.push_plain(key);
                if let Some(value) = value.as_str() {
                    prompt.push_plain("\" string=\"true\">");
                    prompt.push_plain(value);
                } else {
                    prompt.push_plain("\" string=\"false\">");
                    prompt.push_plain(stringify_spaced(value));
                }
                prompt.push_plain("</");
                prompt.push_special(dsml);
                prompt.push_plain("parameter>\n");
            }
            prompt.push_plain("</");
            prompt.push_special(dsml);
            prompt.push_plain("invoke>\n");
        };
        if tool_calls.len() > 1 && !tool_calls.windows(2).all(|pair| pair[0].id <= pair[1].id) {
            let mut sorted_indices: Vec<usize> = (0..tool_calls.len()).collect();
            sorted_indices.sort_by(|&a, &b| tool_calls[a].id.cmp(&tool_calls[b].id));
            for idx in sorted_indices {
                push_one(prompt, &tool_calls[idx]);
            }
        } else {
            for tool_call in tool_calls {
                push_one(prompt, tool_call);
            }
        }
        prompt.push_plain("</");
        prompt.push_special(dsml);
        prompt.push_plain("tool_calls>");
    }
}

impl Default for DeepseekV4Encoding {
    fn default() -> Self {
        Self::new()
    }
}

impl PromptEncoding for DeepseekV4Encoding {
    fn encode(&self, conversation: &Conversation) -> Result<Vec<u32>, EncodingError> {
        self.components
            .encode(&self.render_conversation(conversation))
    }

    fn render_conversation(&self, conversation: &Conversation) -> RenderedPrompt {
        let (system_indices, other_entries) = normalize_message_order(&conversation.messages);
        let renders_tool_prompt = renders_tool_prompt(conversation);
        let has_response_format = matches!(
            conversation.response_format,
            ResponseFormat::JsonObject | ResponseFormat::JsonSchema(_)
        );
        // Earlier reasoning content is rendered only with the tool prompt.
        let drop_thinking = !renders_tool_prompt;
        let thinking_mode = conversation.thinking_mode;

        let (text_cap, special_cap) = estimate_prompt_capacity(conversation, renders_tool_prompt);
        let mut prompt = Prompt::with_capacity(text_cap, special_cap);
        self.components.push_special(&mut prompt, SpecialToken::Bos);
        if thinking_mode {
            match conversation.reasoning_effort {
                Some(ReasoningEffort::Low) => {}
                None | Some(ReasoningEffort::High) | Some(ReasoningEffort::Xhigh) => {
                    prompt.push_plain(REASONING_EFFORT_HIGH);
                }
                Some(ReasoningEffort::Max) => prompt.push_plain(REASONING_EFFORT_MAX),
            }
        }

        let mut image_sources = Vec::new();
        let mut has_system = false;
        for &sys_idx in &system_indices {
            let message = &conversation.messages[sys_idx];
            push_image_sources(&mut image_sources, message);
            if let InputMessage::System { content, .. } = message {
                if has_system {
                    prompt.push_plain("\n\n");
                }
                prompt += content;
                has_system = true;
            }
        }
        if renders_tool_prompt || has_response_format {
            // A conversation without a leading system message receives an empty
            // one first, so the appended tool prompt / response format is
            // always preceded by a blank line.
            has_system = true;
            if renders_tool_prompt {
                if has_system {
                    prompt.push_plain("\n\n");
                }
                self.push_tool_prompt(&mut prompt, &conversation.tools);
            }
            match &conversation.response_format {
                ResponseFormat::Text | ResponseFormat::Regex(_) => {}
                ResponseFormat::JsonObject => {
                    prompt.push_plain("\n\n");
                    prompt.push_plain(JSON_OBJECT_SYSTEM_PROMPT);
                }
                ResponseFormat::JsonSchema(schema) => {
                    prompt.push_plain(
                        "\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n",
                    );
                    prompt.push_plain(stringify_spaced(schema));
                }
            }
        }

        let mut previous_is_user = false;
        let mut previous_is_tool = false;
        let other_len = other_entries.len();
        for (other_pos, entry) in other_entries.iter().enumerate() {
            match entry {
                NormalizedEntry::Single(msg_idx) => {
                    let message = &conversation.messages[*msg_idx];
                    push_image_sources(&mut image_sources, message);
                    match message {
                        InputMessage::User { content, .. } => {
                            if previous_is_user || previous_is_tool {
                                prompt.push_plain("\n\n");
                            } else {
                                self.components
                                    .push_special(&mut prompt, SpecialToken::User);
                            }
                            prompt += content;
                        }
                        InputMessage::Assistant {
                            content,
                            reasoning_content,
                            tool_calls,
                            prefix,
                        } => {
                            self.components
                                .push_special(&mut prompt, SpecialToken::Assistant);
                            if let Some(reasoning_content) = reasoning_content
                                && (*prefix || !drop_thinking)
                            {
                                self.components
                                    .push_special(&mut prompt, SpecialToken::ThinkingStart);
                                self.components
                                    .push_assistant_content(&mut prompt, reasoning_content);
                            }
                            if !thinking_mode || !*prefix || !content.is_empty() {
                                self.components
                                    .push_special(&mut prompt, SpecialToken::ThinkingEnd);
                            }
                            self.components.push_assistant_content(&mut prompt, content);
                            if let Some(tool_calls) = tool_calls {
                                self.push_tool_calls(&mut prompt, tool_calls);
                            }
                            if other_pos + 1 < other_len || !*prefix {
                                self.components.push_special(&mut prompt, SpecialToken::Eos);
                            }
                        }
                        InputMessage::Tool { content, .. } => {
                            if previous_is_tool {
                                prompt.push_plain("\n\n");
                            } else {
                                self.components
                                    .push_special(&mut prompt, SpecialToken::User);
                            }
                            prompt.push_plain("<tool_result>");
                            prompt += content;
                            prompt.push_plain("</tool_result>");
                        }
                        InputMessage::LatestReminder { content } => {
                            self.components
                                .push_special(&mut prompt, SpecialToken::LatestReminder);
                            prompt.push_plain(content);
                        }
                        InputMessage::System { .. } => unreachable!(),
                    }
                    previous_is_user = matches!(message, InputMessage::User { .. });
                    previous_is_tool = matches!(message, InputMessage::Tool { .. });
                }
                NormalizedEntry::MergedUsers(indices) => {
                    if previous_is_user || previous_is_tool {
                        prompt.push_plain("\n\n");
                    } else {
                        self.components
                            .push_special(&mut prompt, SpecialToken::User);
                    }
                    let mut has_non_empty = false;
                    for &msg_idx in indices {
                        let message = &conversation.messages[msg_idx];
                        push_image_sources(&mut image_sources, message);
                        if let InputMessage::User { content, .. } = message
                            && !content.is_empty()
                        {
                            if has_non_empty {
                                prompt.push_plain("\n\n");
                            }
                            prompt += content;
                            has_non_empty = true;
                        }
                    }
                    previous_is_user = true;
                    previous_is_tool = false;
                }
            }
        }
        let last_message = other_entries.last().and_then(|entry| match entry {
            NormalizedEntry::Single(idx) => Some(&conversation.messages[*idx]),
            NormalizedEntry::MergedUsers(_) => None,
        });
        if !is_prefix_continuation_msg(last_message) {
            self.components
                .push_special(&mut prompt, SpecialToken::Assistant);
            self.components.push_special(
                &mut prompt,
                if thinking_mode {
                    SpecialToken::ThinkingStart
                } else {
                    SpecialToken::ThinkingEnd
                },
            );
        }
        if conversation.tool_choice == ToolChoice::Required && renders_tool_prompt {
            prompt.push_plain("\n\n<");
            self.components.push_special(&mut prompt, SpecialToken::Dsml);
            prompt.push_plain("tool_calls>\n");
        }
        into_rendered_prompt(prompt, image_sources)
    }
}

enum NormalizedEntry {
    Single(usize),
    MergedUsers(Vec<usize>),
}

/// Compute the normalized rendering order of `messages` as indices without
/// cloning any [`InputMessage`].
///
/// Non-empty system messages are moved to the start in their original order
/// and empty ones are dropped. After the system messages are moved, adjacent
/// user messages are grouped into one entry so their non-empty contents are
/// joined with a blank line and their image sources are concatenated. The
/// messages that follow each assistant message with tool calls, one per tool
/// call, are sorted by tool call ID; a tool result without an ID sorts first,
/// and messages that are not tool results follow the tool results in their
/// original order.
fn normalize_message_order(messages: &[InputMessage]) -> (Vec<usize>, Vec<NormalizedEntry>) {
    let mut system_indices = Vec::new();
    let mut other_entries: Vec<NormalizedEntry> = Vec::with_capacity(messages.len());
    for (idx, message) in messages.iter().enumerate() {
        match message {
            InputMessage::System { content, .. } => {
                if !content.is_empty() {
                    system_indices.push(idx);
                }
            }
            InputMessage::User { .. } => match other_entries.last_mut() {
                Some(NormalizedEntry::MergedUsers(indices)) => indices.push(idx),
                Some(entry @ NormalizedEntry::Single(_)) => {
                    let NormalizedEntry::Single(prev_idx) = *entry else {
                        unreachable!()
                    };
                    if matches!(messages[prev_idx], InputMessage::User { .. }) {
                        *entry = NormalizedEntry::MergedUsers(vec![prev_idx, idx]);
                    } else {
                        other_entries.push(NormalizedEntry::Single(idx));
                    }
                }
                None => other_entries.push(NormalizedEntry::Single(idx)),
            },
            _ => other_entries.push(NormalizedEntry::Single(idx)),
        }
    }

    let mut tool_result_ranges = Vec::new();
    for (index, entry) in other_entries.iter().enumerate() {
        if let NormalizedEntry::Single(msg_idx) = entry
            && let InputMessage::Assistant {
                tool_calls: Some(tool_calls),
                ..
            } = &messages[*msg_idx]
            && !tool_calls.is_empty()
        {
            tool_result_ranges.push(index + 1..index + 1 + tool_calls.len());
        }
    }
    for range in tool_result_ranges {
        // A range that extends past the last message has no complete set of
        // results and keeps its order.
        let Some(results) = other_entries.get_mut(range) else {
            continue;
        };
        results.sort_by(|a, b| {
            tool_result_sort_key(a, messages).cmp(&tool_result_sort_key(b, messages))
        });
    }

    (system_indices, other_entries)
}

/// Return the sort key of an entry in a tool-result range: tool results sort
/// before other messages and, among themselves, by tool call ID with a
/// missing ID first. The key is a total order, so the sort is defined for a
/// range that contains a message that is not a tool result.
fn tool_result_sort_key<'a>(
    entry: &NormalizedEntry,
    messages: &'a [InputMessage],
) -> (bool, Option<&'a str>) {
    match entry {
        NormalizedEntry::Single(idx) => match &messages[*idx] {
            InputMessage::Tool { tool_call_id, .. } => (false, tool_call_id.as_deref()),
            _ => (true, None),
        },
        NormalizedEntry::MergedUsers(_) => (true, None),
    }
}
