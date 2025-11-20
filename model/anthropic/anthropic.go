// Copyright 2025 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Package anthropic implements the [model.LLM] interface for Anthropic Claude models.
package anthropic

import (
	"context"
	"encoding/json"
	"fmt"
	"iter"

	"github.com/anthropics/anthropic-sdk-go"
	"github.com/anthropics/anthropic-sdk-go/option"
	"google.golang.org/genai"

	"google.golang.org/adk/model"
)

// Config holds configuration for the Anthropic client.
type Config struct {
	APIKey  string
	BaseURL string // Optional: custom base URL for API-compatible services
}

type anthropicModel struct {
	client anthropic.Client
	name   string
}

// NewModel returns [model.LLM], backed by the Anthropic API.
//
// It uses the provided configuration to initialize the underlying client.
// The modelName specifies which Claude model to target
// (e.g., "claude-sonnet-4-20250514", "claude-3-5-sonnet-20241022").
func NewModel(modelName string, cfg *Config) (model.LLM, error) {
	if cfg == nil || cfg.APIKey == "" {
		return nil, fmt.Errorf("API key is required")
	}

	opts := []option.RequestOption{
		option.WithAPIKey(cfg.APIKey),
	}

	if cfg.BaseURL != "" {
		opts = append(opts, option.WithBaseURL(cfg.BaseURL))
	}

	client := anthropic.NewClient(opts...)

	return &anthropicModel{
		client: client,
		name:   modelName,
	}, nil
}

func (m *anthropicModel) Name() string {
	return m.name
}

// GenerateContent calls the underlying Anthropic model.
func (m *anthropicModel) GenerateContent(ctx context.Context, req *model.LLMRequest, stream bool) iter.Seq2[*model.LLMResponse, error] {
	if stream {
		return m.generateStream(ctx, req)
	}

	return func(yield func(*model.LLMResponse, error) bool) {
		resp, err := m.generate(ctx, req)
		yield(resp, err)
	}
}

// generate calls the model synchronously.
func (m *anthropicModel) generate(ctx context.Context, req *model.LLMRequest) (*model.LLMResponse, error) {
	messages, systemPrompt, err := convertToAnthropicMessages(req.Contents)
	if err != nil {
		return nil, fmt.Errorf("failed to convert messages: %w", err)
	}

	params := anthropic.MessageNewParams{
		Model:     anthropic.Model(m.name),
		Messages:  messages,
		MaxTokens: int64(getMaxTokens(req.Config)),
	}

	if systemPrompt != "" {
		params.System = []anthropic.TextBlockParam{
			{Text: systemPrompt},
		}
	}

	// Add tools if available
	if tools := convertToAnthropicTools(req.Config); len(tools) > 0 {
		params.Tools = tools
	}

	// Set temperature if configured
	if req.Config != nil && req.Config.Temperature != nil {
		params.Temperature = anthropic.Float(float64(*req.Config.Temperature))
	}

	resp, err := m.client.Messages.New(ctx, params)
	if err != nil {
		return nil, fmt.Errorf("failed to call Anthropic model: %w", err)
	}

	return convertFromAnthropicResponse(resp), nil
}

// generateStream returns a stream of responses from the model.
func (m *anthropicModel) generateStream(ctx context.Context, req *model.LLMRequest) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		messages, systemPrompt, err := convertToAnthropicMessages(req.Contents)
		if err != nil {
			yield(nil, fmt.Errorf("failed to convert messages: %w", err))
			return
		}

		params := anthropic.MessageNewParams{
			Model:     anthropic.Model(m.name),
			Messages:  messages,
			MaxTokens: int64(getMaxTokens(req.Config)),
		}

		if systemPrompt != "" {
			params.System = []anthropic.TextBlockParam{
				{Text: systemPrompt},
			}
		}

		// Add tools if available
		if tools := convertToAnthropicTools(req.Config); len(tools) > 0 {
			params.Tools = tools
		}

		// Set temperature if configured
		if req.Config != nil && req.Config.Temperature != nil {
			params.Temperature = anthropic.Float(float64(*req.Config.Temperature))
		}

		stream := m.client.Messages.NewStreaming(ctx, params)

		var currentText string
		var finalMessage *anthropic.Message

		for stream.Next() {
			event := stream.Current()

			// Handle text delta events
			if event.Type == "content_block_delta" {
				if event.Delta.Type == "text_delta" {
					currentText += event.Delta.Text
					// Yield partial text response
					resp := &model.LLMResponse{
						Content: &genai.Content{
							Role:  "model",
							Parts: []*genai.Part{genai.NewPartFromText(currentText)},
						},
						Partial: true,
					}
					if !yield(resp, nil) {
						return
					}
				}
			}

			// Capture final message from message_delta event
			if event.Type == "message_delta" {
				// Build final message from accumulated content
				finalMessage = &anthropic.Message{
					StopReason: event.Delta.StopReason,
				}
			}
		}

		if err := stream.Err(); err != nil {
			yield(nil, err)
			return
		}

		// Final response - create from accumulated text
		resp := &model.LLMResponse{
			Content: &genai.Content{
				Role:  "model",
				Parts: []*genai.Part{genai.NewPartFromText(currentText)},
			},
			TurnComplete: true,
		}
		if finalMessage != nil {
			// Map finish reason
			switch finalMessage.StopReason {
			case "end_turn":
				resp.FinishReason = genai.FinishReasonStop
			case "max_tokens":
				resp.FinishReason = genai.FinishReasonMaxTokens
			case "tool_use":
				resp.FinishReason = genai.FinishReasonStop
			}
		}
		yield(resp, nil)
	}
}

// convertToAnthropicMessages converts genai.Content to Anthropic message format.
func convertToAnthropicMessages(contents []*genai.Content) ([]anthropic.MessageParam, string, error) {
	var messages []anthropic.MessageParam
	var systemPrompt string

	for _, content := range contents {
		if content == nil {
			continue
		}

		// Handle system prompt separately
		if content.Role == "system" {
			for _, part := range content.Parts {
				if part.Text != "" {
					systemPrompt += part.Text
				}
			}
			continue
		}

		var blocks []anthropic.ContentBlockParamUnion

		for _, part := range content.Parts {
			if part == nil {
				continue
			}

			switch {
			case part.Text != "":
				blocks = append(blocks, anthropic.NewTextBlock(part.Text))

			case part.InlineData != nil:
				// Handle image data
				blocks = append(blocks, anthropic.NewImageBlockBase64(
					part.InlineData.MIMEType,
					string(part.InlineData.Data),
				))

			case part.FunctionCall != nil:
				// Convert function call to tool use - assistant messages with tool calls
				// Note: This is typically used when replaying assistant responses
				argsJSON, err := json.Marshal(part.FunctionCall.Args)
				if err != nil {
					return nil, "", fmt.Errorf("failed to marshal function args: %w", err)
				}
				// Use text block as placeholder since tool_use blocks are generated by the model
				blocks = append(blocks, anthropic.NewTextBlock(fmt.Sprintf("[Tool call: %s(%s)]", part.FunctionCall.Name, string(argsJSON))))

			case part.FunctionResponse != nil:
				// Convert function response to tool result
				var resultContent string
				if part.FunctionResponse.Response != nil {
					if jsonBytes, err := json.Marshal(part.FunctionResponse.Response); err == nil {
						resultContent = string(jsonBytes)
					}
				}

				blocks = append(blocks, anthropic.NewToolResultBlock(
					part.FunctionResponse.ID,
					resultContent,
					false,
				))
			}
		}

		if len(blocks) == 0 {
			continue
		}

		// Map roles
		role := anthropic.MessageParamRoleUser
		if content.Role == "model" || content.Role == "assistant" {
			role = anthropic.MessageParamRoleAssistant
		}

		messages = append(messages, anthropic.MessageParam{
			Role:    role,
			Content: blocks,
		})
	}

	return messages, systemPrompt, nil
}

// convertFromAnthropicResponse converts Anthropic response to LLMResponse.
func convertFromAnthropicResponse(resp *anthropic.Message) *model.LLMResponse {
	var parts []*genai.Part

	for _, block := range resp.Content {
		switch block.Type {
		case "text":
			parts = append(parts, genai.NewPartFromText(block.Text))

		case "tool_use":
			// Convert tool use to function call
			var args map[string]any
			if err := json.Unmarshal(block.Input, &args); err != nil {
				args = make(map[string]any)
			}
			parts = append(parts, &genai.Part{
				FunctionCall: &genai.FunctionCall{
					ID:   block.ID,
					Name: block.Name,
					Args: args,
				},
			})
		}
	}

	content := &genai.Content{
		Role:  "model",
		Parts: parts,
	}

	// Map finish reason
	var finishReason genai.FinishReason
	switch resp.StopReason {
	case "end_turn":
		finishReason = genai.FinishReasonStop
	case "max_tokens":
		finishReason = genai.FinishReasonMaxTokens
	case "tool_use":
		finishReason = genai.FinishReasonStop
	default:
		finishReason = genai.FinishReasonOther
	}

	return &model.LLMResponse{
		Content:      content,
		FinishReason: finishReason,
		UsageMetadata: &genai.GenerateContentResponseUsageMetadata{
			PromptTokenCount:     int32(resp.Usage.InputTokens),
			CandidatesTokenCount: int32(resp.Usage.OutputTokens),
			TotalTokenCount:      int32(resp.Usage.InputTokens + resp.Usage.OutputTokens),
		},
	}
}

// convertToAnthropicTools converts genai tools to Anthropic tool format.
func convertToAnthropicTools(config *genai.GenerateContentConfig) []anthropic.ToolUnionParam {
	if config == nil || len(config.Tools) == 0 {
		return nil
	}

	var tools []anthropic.ToolUnionParam

	for _, tool := range config.Tools {
		for _, funcDecl := range tool.FunctionDeclarations {
			if funcDecl == nil {
				continue
			}

			inputSchema := make(map[string]interface{})
			inputSchema["type"] = "object"
			if funcDecl.Parameters != nil {
				if funcDecl.Parameters.Properties != nil {
					props := make(map[string]interface{})
					for name, prop := range funcDecl.Parameters.Properties {
						propMap := make(map[string]interface{})
						propMap["type"] = prop.Type
						if prop.Description != "" {
							propMap["description"] = prop.Description
						}
						props[name] = propMap
					}
					inputSchema["properties"] = props
				}
				if len(funcDecl.Parameters.Required) > 0 {
					inputSchema["required"] = funcDecl.Parameters.Required
				}
			}

			tools = append(tools, anthropic.ToolUnionParam{
				OfTool: &anthropic.ToolParam{
					Name:        funcDecl.Name,
					Description: anthropic.String(funcDecl.Description),
					InputSchema: anthropic.ToolInputSchemaParam{
						Properties: inputSchema,
					},
				},
			})
		}
	}

	return tools
}

// getMaxTokens returns the max tokens from config or a default value.
func getMaxTokens(config *genai.GenerateContentConfig) int {
	if config != nil && config.MaxOutputTokens != 0 {
		return int(config.MaxOutputTokens)
	}
	return 4096 // Default max tokens for Claude
}
