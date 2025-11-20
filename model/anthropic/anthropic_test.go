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

package anthropic

import (
	"testing"

	"google.golang.org/genai"
)

func TestNewModel(t *testing.T) {
	tests := []struct {
		name      string
		modelName string
		cfg       *Config
		wantErr   bool
	}{
		{
			name:      "valid config",
			modelName: "claude-sonnet-4-20250514",
			cfg: &Config{
				APIKey: "test-api-key",
			},
			wantErr: false,
		},
		{
			name:      "nil config",
			modelName: "claude-sonnet-4-20250514",
			cfg:       nil,
			wantErr:   true,
		},
		{
			name:      "empty API key",
			modelName: "claude-sonnet-4-20250514",
			cfg: &Config{
				APIKey: "",
			},
			wantErr: true,
		},
		{
			name:      "with custom base URL",
			modelName: "claude-sonnet-4-20250514",
			cfg: &Config{
				APIKey:  "test-api-key",
				BaseURL: "https://custom.api.com",
			},
			wantErr: false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			model, err := NewModel(tt.modelName, tt.cfg)
			if (err != nil) != tt.wantErr {
				t.Errorf("NewModel() error = %v, wantErr %v", err, tt.wantErr)
				return
			}
			if !tt.wantErr && model == nil {
				t.Error("NewModel() returned nil model without error")
			}
			if !tt.wantErr && model.Name() != tt.modelName {
				t.Errorf("Name() = %v, want %v", model.Name(), tt.modelName)
			}
		})
	}
}

func TestConvertToAnthropicMessages(t *testing.T) {
	tests := []struct {
		name             string
		contents         []*genai.Content
		wantMsgCount     int
		wantSystemPrompt string
		wantErr          bool
	}{
		{
			name: "simple user message",
			contents: []*genai.Content{
				{
					Role:  "user",
					Parts: []*genai.Part{genai.NewPartFromText("Hello")},
				},
			},
			wantMsgCount:     1,
			wantSystemPrompt: "",
			wantErr:          false,
		},
		{
			name: "system prompt",
			contents: []*genai.Content{
				{
					Role:  "system",
					Parts: []*genai.Part{genai.NewPartFromText("You are helpful")},
				},
				{
					Role:  "user",
					Parts: []*genai.Part{genai.NewPartFromText("Hello")},
				},
			},
			wantMsgCount:     1,
			wantSystemPrompt: "You are helpful",
			wantErr:          false,
		},
		{
			name: "conversation",
			contents: []*genai.Content{
				{
					Role:  "user",
					Parts: []*genai.Part{genai.NewPartFromText("Hello")},
				},
				{
					Role:  "model",
					Parts: []*genai.Part{genai.NewPartFromText("Hi there!")},
				},
				{
					Role:  "user",
					Parts: []*genai.Part{genai.NewPartFromText("How are you?")},
				},
			},
			wantMsgCount:     3,
			wantSystemPrompt: "",
			wantErr:          false,
		},
		{
			name:             "empty contents",
			contents:         []*genai.Content{},
			wantMsgCount:     0,
			wantSystemPrompt: "",
			wantErr:          false,
		},
		{
			name: "function call",
			contents: []*genai.Content{
				{
					Role: "model",
					Parts: []*genai.Part{
						{
							FunctionCall: &genai.FunctionCall{
								ID:   "call_123",
								Name: "get_weather",
								Args: map[string]any{"location": "NYC"},
							},
						},
					},
				},
			},
			wantMsgCount:     1,
			wantSystemPrompt: "",
			wantErr:          false,
		},
		{
			name: "function response",
			contents: []*genai.Content{
				{
					Role: "user",
					Parts: []*genai.Part{
						{
							FunctionResponse: &genai.FunctionResponse{
								ID:       "call_123",
								Name:     "get_weather",
								Response: map[string]any{"temperature": 72},
							},
						},
					},
				},
			},
			wantMsgCount:     1,
			wantSystemPrompt: "",
			wantErr:          false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			messages, systemPrompt, err := convertToAnthropicMessages(tt.contents)
			if (err != nil) != tt.wantErr {
				t.Errorf("convertToAnthropicMessages() error = %v, wantErr %v", err, tt.wantErr)
				return
			}
			if len(messages) != tt.wantMsgCount {
				t.Errorf("convertToAnthropicMessages() got %d messages, want %d", len(messages), tt.wantMsgCount)
			}
			if systemPrompt != tt.wantSystemPrompt {
				t.Errorf("convertToAnthropicMessages() systemPrompt = %v, want %v", systemPrompt, tt.wantSystemPrompt)
			}
		})
	}
}

func TestGetMaxTokens(t *testing.T) {
	tests := []struct {
		name   string
		config *genai.GenerateContentConfig
		want   int
	}{
		{
			name:   "nil config",
			config: nil,
			want:   4096,
		},
		{
			name:   "empty config",
			config: &genai.GenerateContentConfig{},
			want:   4096,
		},
		{
			name: "custom max tokens",
			config: &genai.GenerateContentConfig{
				MaxOutputTokens: 2048,
			},
			want: 2048,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := getMaxTokens(tt.config)
			if got != tt.want {
				t.Errorf("getMaxTokens() = %v, want %v", got, tt.want)
			}
		})
	}
}

func TestConvertToAnthropicTools(t *testing.T) {
	tests := []struct {
		name      string
		config    *genai.GenerateContentConfig
		wantCount int
	}{
		{
			name:      "nil config",
			config:    nil,
			wantCount: 0,
		},
		{
			name: "no tools",
			config: &genai.GenerateContentConfig{
				Tools: []*genai.Tool{},
			},
			wantCount: 0,
		},
		{
			name: "single tool",
			config: &genai.GenerateContentConfig{
				Tools: []*genai.Tool{
					{
						FunctionDeclarations: []*genai.FunctionDeclaration{
							{
								Name:        "get_weather",
								Description: "Get the weather",
								Parameters: &genai.Schema{
									Type: "object",
									Properties: map[string]*genai.Schema{
										"location": {
											Type:        "string",
											Description: "The city",
										},
									},
									Required: []string{"location"},
								},
							},
						},
					},
				},
			},
			wantCount: 1,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			tools := convertToAnthropicTools(tt.config)
			if len(tools) != tt.wantCount {
				t.Errorf("convertToAnthropicTools() got %d tools, want %d", len(tools), tt.wantCount)
			}
		})
	}
}

