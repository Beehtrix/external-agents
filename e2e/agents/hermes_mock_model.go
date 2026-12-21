package agents

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
	"time"

	"gopkg.in/yaml.v3"
)

// HERMES_E2E_MODEL=mock runs the Hermes lifecycle suite against a scripted,
// local OpenAI-compatible chat endpoint instead of a real model, so the live
// Hermes CLI, its plugin hooks and the Entire observer run end to end without
// credentials or network access.
const (
	hermesMockModelEnv  = "HERMES_E2E_MODEL"
	hermesMockModelName = "mock-model"
)

var (
	// hermesMockFilePrompt matches the shared lifecycle prompts, e.g.
	// "Create a file called foo.txt containing 'foo'" and
	// "Create a file called hello.txt with the content 'hello world'".
	hermesMockFilePrompt = regexp.MustCompile(`file called\s+([\w./-]+?)\s+(?:with (?:the )?(?:content\s+)?|containing\s+)'([^']*)'`)
	// hermesMockWorkdir reads the working directory Hermes states in its
	// system prompt ("Current working directory: /path").
	hermesMockWorkdir = regexp.MustCompile(`(?m)^Current working directory:[ \t]*(\S[^\r\n]*?)[ \t]*$`)

	hermesMockOnce sync.Once
	hermesMockURL  string
	errHermesMock  error
)

func hermesMockModelEnabled() bool {
	return strings.TrimSpace(os.Getenv(hermesMockModelEnv)) == "mock"
}

// startHermesMockModel starts the scripted endpoint once per process and
// returns its base URL. The server lives until the test process exits.
func startHermesMockModel() (string, error) {
	hermesMockOnce.Do(func() {
		var lc net.ListenConfig
		listener, err := lc.Listen(context.Background(), "tcp", "127.0.0.1:0")
		if err != nil {
			errHermesMock = fmt.Errorf("listen for Hermes mock model: %w", err)
			return
		}
		server := &http.Server{Handler: hermesMockHandler(), ReadHeaderTimeout: 10 * time.Second}
		go func() { _ = server.Serve(listener) }()
		// Plain HTTP on the loopback listener: the endpoint never leaves
		// this host, and Hermes's custom provider takes any base URL.
		hermesMockURL = (&url.URL{Scheme: "http", Host: listener.Addr().String(), Path: "/v1"}).String()
	})
	return hermesMockURL, errHermesMock
}

type hermesMockMessage struct {
	Role    string          `json:"role"`
	Content json.RawMessage `json:"content"`
}

type hermesMockRequest struct {
	Model    string              `json:"model"`
	Messages []hermesMockMessage `json:"messages"`
	Tools    []struct {
		Function struct {
			Name string `json:"name"`
		} `json:"function"`
	} `json:"tools"`
	Stream bool `json:"stream"`
}

// hermesMockReply is either a single tool call or a final text answer.
type hermesMockReply struct {
	Text     string
	ToolName string
	ToolArgs map[string]string
}

// text flattens string content and OpenAI content-part arrays.
func (m hermesMockMessage) text() string {
	var s string
	if err := json.Unmarshal(m.Content, &s); err == nil {
		return s
	}
	var parts []struct {
		Text string `json:"text"`
	}
	if err := json.Unmarshal(m.Content, &parts); err != nil {
		return ""
	}
	var b strings.Builder
	for _, part := range parts {
		b.WriteString(part.Text)
	}
	return b.String()
}

func decideHermesMockReply(req hermesMockRequest) hermesMockReply {
	if len(req.Messages) == 0 {
		return hermesMockReply{Text: "OK."}
	}
	last := req.Messages[len(req.Messages)-1]
	if last.Role == "tool" {
		return hermesMockReply{Text: "Done. The file has been created."}
	}
	if last.Role != "user" || !hermesMockOffersTool(req, "write_file") {
		return hermesMockReply{Text: "OK."}
	}
	match := hermesMockFilePrompt.FindStringSubmatch(last.text())
	if match == nil {
		return hermesMockReply{Text: "OK."}
	}
	path, ok := hermesMockTarget(match[1], hermesMockSystemWorkdir(req))
	if !ok {
		return hermesMockReply{Text: "OK."}
	}
	return hermesMockReply{ToolName: "write_file", ToolArgs: map[string]string{"path": path, "content": match[2]}}
}

// hermesMockTarget keeps every scripted write inside the working directory
// Hermes reports. The observer attributes a write only through an absolute
// target or an explicit workdir, never through the process directory, so a
// relative name is anchored to that directory. Without one, a relative name
// is sent unchanged and the run shows that no session was recorded; an
// absolute name is refused because nothing confines it.
func hermesMockTarget(name, workdir string) (string, bool) {
	if !filepath.IsAbs(name) {
		if !filepath.IsLocal(name) {
			return "", false
		}
		if workdir == "" {
			return name, true
		}
		return filepath.Join(workdir, name), true
	}
	if workdir == "" {
		return "", false
	}
	name = filepath.Clean(name)
	if rel, err := filepath.Rel(filepath.Clean(workdir), name); err != nil || !filepath.IsLocal(rel) {
		return "", false
	}
	return name, true
}

func hermesMockOffersTool(req hermesMockRequest, name string) bool {
	for _, tool := range req.Tools {
		if tool.Function.Name == name {
			return true
		}
	}
	return false
}

func hermesMockSystemWorkdir(req hermesMockRequest) string {
	for _, message := range req.Messages {
		if message.Role != "system" {
			continue
		}
		if match := hermesMockWorkdir.FindStringSubmatch(message.text()); match != nil && filepath.IsAbs(match[1]) {
			return filepath.Clean(match[1])
		}
	}
	return ""
}

func hermesMockHandler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /v1/models", func(w http.ResponseWriter, _ *http.Request) {
		writeHermesMockJSON(w, map[string]any{
			"object": "list",
			"data":   []map[string]any{{"id": hermesMockModelName, "object": "model", "owned_by": "e2e"}},
		})
	})
	mux.HandleFunc("POST /v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		var req hermesMockRequest
		if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 16<<20)).Decode(&req); err != nil {
			http.Error(w, `{"error":{"message":"invalid request"}}`, http.StatusBadRequest)
			return
		}
		reply := decideHermesMockReply(req)
		if req.Stream {
			writeHermesMockStream(w, req.Model, reply)
			return
		}
		completion, err := hermesMockCompletion(req.Model, reply)
		if err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
		writeHermesMockJSON(w, completion)
	})
	return mux
}

func hermesMockCompletion(model string, reply hermesMockReply) (map[string]any, error) {
	message := map[string]any{"role": "assistant", "content": reply.Text}
	finish := "stop"
	if reply.ToolName != "" {
		call, err := hermesMockToolCall(reply, false)
		if err != nil {
			return nil, err
		}
		message = map[string]any{"role": "assistant", "content": nil, "tool_calls": []any{call}}
		finish = "tool_calls"
	}
	return map[string]any{
		"id":      hermesMockResponseID(),
		"object":  "chat.completion",
		"created": time.Now().Unix(),
		"model":   hermesMockResponseModel(model),
		"choices": []any{map[string]any{"index": 0, "message": message, "finish_reason": finish}},
		"usage":   hermesMockUsage(),
	}, nil
}

func hermesMockToolCall(reply hermesMockReply, streamed bool) (map[string]any, error) {
	args, err := json.Marshal(reply.ToolArgs)
	if err != nil {
		return nil, fmt.Errorf("encode %s arguments: %w", reply.ToolName, err)
	}
	call := map[string]any{
		"id":       "call_" + hermesMockResponseID(),
		"type":     "function",
		"function": map[string]any{"name": reply.ToolName, "arguments": string(args)},
	}
	if streamed {
		call["index"] = 0
	}
	return call, nil
}

func writeHermesMockStream(w http.ResponseWriter, model string, reply hermesMockReply) {
	id, created, model := hermesMockResponseID(), time.Now().Unix(), hermesMockResponseModel(model)
	chunk := func(choices []any, extra map[string]any) map[string]any {
		value := map[string]any{"id": id, "object": "chat.completion.chunk", "created": created, "model": model, "choices": choices}
		for key, v := range extra {
			value[key] = v
		}
		return value
	}
	delta := map[string]any{"role": "assistant", "content": reply.Text}
	finish := "stop"
	if reply.ToolName != "" {
		call, err := hermesMockToolCall(reply, true)
		if err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
		delta = map[string]any{"role": "assistant", "content": nil, "tool_calls": []any{call}}
		finish = "tool_calls"
	}
	events := []map[string]any{
		chunk([]any{map[string]any{"index": 0, "delta": delta, "finish_reason": nil}}, nil),
		chunk([]any{map[string]any{"index": 0, "delta": map[string]any{}, "finish_reason": finish}}, nil),
		chunk([]any{}, map[string]any{"usage": hermesMockUsage()}),
	}
	// Encode every event before the first write, so a failure can still
	// become an HTTP error instead of a truncated stream.
	var body strings.Builder
	for _, event := range events {
		data, err := json.Marshal(event)
		if err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
		body.WriteString("data: " + string(data) + "\n\n")
	}
	body.WriteString("data: [DONE]\n\n")
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	_, _ = io.WriteString(w, body.String())
}

func writeHermesMockJSON(w http.ResponseWriter, value any) {
	data, err := json.Marshal(value)
	if err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	_, _ = w.Write(append(data, '\n'))
}

func hermesMockResponseID() string {
	return fmt.Sprintf("mock%d", time.Now().UnixNano())
}

func hermesMockResponseModel(model string) string {
	if model == "" {
		return hermesMockModelName
	}
	return model
}

func hermesMockUsage() map[string]int {
	return map[string]int{"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
}

// prepareHermesHome merges what an unattended run needs into the disposable
// profile's config.yaml, keeping every other key (including the plugin
// enablement written by `entire enable`):
//   - telemetry.shared_metrics: Hermes's own "No thanks" answer, added only when
//     the profile has not answered (absent or null). An unanswered profile opens a consent
//     picker on the first interactive start, before the input prompt.
//   - security.allow_lazy_installs: false, when modelBaseURL is set and the
//     profile does not set it, so a fresh profile skips Hermes's background
//     install of its default plugins.
//   - model: the scripted endpoint, when modelBaseURL is set.
func prepareHermesHome(home, modelBaseURL string) error {
	path := filepath.Join(home, "config.yaml")
	root := &yaml.Node{Kind: yaml.DocumentNode, Content: []*yaml.Node{{Kind: yaml.MappingNode, Tag: "!!map"}}}
	data, err := os.ReadFile(path)
	switch {
	case err == nil && strings.TrimSpace(string(data)) != "":
		if err := yaml.Unmarshal(data, root); err != nil {
			return fmt.Errorf("parse %s: %w", path, err)
		}
		if len(root.Content) != 1 || root.Content[0].Kind != yaml.MappingNode {
			return fmt.Errorf("%s must contain a YAML mapping", path)
		}
	case err != nil && !errors.Is(err, os.ErrNotExist):
		return fmt.Errorf("read %s: %w", path, err)
	}
	mapping := root.Content[0]

	if err := setHermesYAMLDefault(mapping, "telemetry", "shared_metrics",
		map[string]any{"enabled": false, "send": false, "offer_version": 2}); err != nil {
		return err
	}
	if modelBaseURL != "" {
		// A fresh profile's first start otherwise fetches and installs Hermes's
		// default plugins in a detached child (about 40 s, network included),
		// and the next test's start can stall behind it. The scripted model
		// needs none of them.
		if err := setHermesYAMLDefault(mapping, "security", "allow_lazy_installs", false); err != nil {
			return err
		}
		if err := setHermesYAMLValue(mapping, "model", map[string]any{
			"provider":       "custom",
			"base_url":       modelBaseURL,
			"default":        hermesMockModelName,
			"api_key":        "e2e-mock-model",
			"context_length": 131072,
		}); err != nil {
			return err
		}
	}

	out, err := yaml.Marshal(root)
	if err != nil {
		return fmt.Errorf("encode %s: %w", path, err)
	}
	if err := os.MkdirAll(home, 0o700); err != nil {
		return fmt.Errorf("create %s: %w", home, err)
	}
	if err := os.WriteFile(path, out, 0o600); err != nil {
		return fmt.Errorf("write %s: %w", path, err)
	}
	return nil
}

func hermesYAMLValue(mapping *yaml.Node, key string) *yaml.Node {
	for i := 0; i+1 < len(mapping.Content); i += 2 {
		if mapping.Content[i].Value == key {
			return mapping.Content[i+1]
		}
	}
	return nil
}

// setHermesYAMLDefault sets section.key to value unless the profile already
// gives that key a non-null value, keeping the section's other keys.
func setHermesYAMLDefault(mapping *yaml.Node, section, key string, value any) error {
	node := hermesYAMLValue(mapping, section)
	if hermesYAMLNull(node) {
		return setHermesYAMLValue(mapping, section, map[string]any{key: value})
	}
	if node.Kind != yaml.MappingNode {
		return fmt.Errorf("config.yaml %s must be a mapping", section)
	}
	if !hermesYAMLNull(hermesYAMLValue(node, key)) {
		return nil
	}
	return setHermesYAMLValue(node, key, value)
}

func hermesYAMLNull(node *yaml.Node) bool {
	return node == nil || (node.Kind == yaml.ScalarNode && node.ShortTag() == "!!null")
}

func setHermesYAMLValue(mapping *yaml.Node, key string, value any) error {
	node := &yaml.Node{}
	if err := node.Encode(value); err != nil {
		return fmt.Errorf("encode %s: %w", key, err)
	}
	for i := 0; i+1 < len(mapping.Content); i += 2 {
		if mapping.Content[i].Value == key {
			mapping.Content[i+1] = node
			return nil
		}
	}
	mapping.Content = append(mapping.Content, &yaml.Node{Kind: yaml.ScalarNode, Tag: "!!str", Value: key}, node)
	return nil
}
