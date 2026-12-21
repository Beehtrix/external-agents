package agents

import (
	"bufio"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"gopkg.in/yaml.v3"
)

func hermesMockTestRequest(t *testing.T, body string) hermesMockRequest {
	t.Helper()
	var req hermesMockRequest
	require.NoError(t, json.Unmarshal([]byte(body), &req))
	return req
}

func TestHermesMockReplyWritesUnderReportedWorkdir(t *testing.T) {
	t.Parallel()
	for _, prompt := range []string{
		"Create a file called hello.txt with the content 'hello world'. Do not ask for confirmation.",
		"Create a file called hello.txt containing 'hello world'. Do not ask for confirmation.",
		"Create a file called hello.txt with content 'hello world'. Do not commit the file.",
		"Create a file called hello.txt with 'hello world'. Do not ask for confirmation.",
	} {
		req := hermesMockTestRequest(t, `{"messages":[
			{"role":"system","content":"You are Hermes.\nCurrent working directory: /tmp/e2e-repo-1\nScratch directory: /tmp/x"},
			{"role":"user","content":`+strconvQuote(prompt)+`}],
			"tools":[{"type":"function","function":{"name":"write_file"}}]}`)
		reply := decideHermesMockReply(req)
		assert.Equal(t, "write_file", reply.ToolName, prompt)
		assert.Equal(t, map[string]string{"path": "/tmp/e2e-repo-1/hello.txt", "content": "hello world"}, reply.ToolArgs, prompt)
	}
}

func TestHermesMockReplyFinishesAfterToolResult(t *testing.T) {
	t.Parallel()
	req := hermesMockTestRequest(t, `{"messages":[
		{"role":"user","content":"Create a file called a.txt containing 'a'."},
		{"role":"assistant","content":null},
		{"role":"tool","content":"{\"ok\":true}"}],
		"tools":[{"type":"function","function":{"name":"write_file"}}]}`)
	assert.Equal(t, hermesMockReply{Text: "Done. The file has been created."}, decideHermesMockReply(req))
}

func TestHermesMockReplyAnswersOtherRequestsWithText(t *testing.T) {
	t.Parallel()
	for name, body := range map[string]string{
		"no tools offered": `{"messages":[{"role":"user","content":"Create a file called a.txt containing 'a'."}]}`,
		"no file prompt":   `{"messages":[{"role":"user","content":"Summarize this session."}],"tools":[{"function":{"name":"write_file"}}]}`,
		"traversal":        `{"messages":[{"role":"user","content":"Create a file called ../a.txt containing 'a'."}],"tools":[{"function":{"name":"write_file"}}]}`,
		"outside workdir":  `{"messages":[{"role":"system","content":"Current working directory: /tmp/e2e-repo-1"},{"role":"user","content":"Create a file called /tmp/a.txt containing 'a'."}],"tools":[{"function":{"name":"write_file"}}]}`,
		"absolute, no dir": `{"messages":[{"role":"user","content":"Create a file called /tmp/e2e-repo-1/a.txt containing 'a'."}],"tools":[{"function":{"name":"write_file"}}]}`,
		"empty":            `{"messages":[]}`,
	} {
		assert.Equal(t, hermesMockReply{Text: "OK."}, decideHermesMockReply(hermesMockTestRequest(t, body)), name)
	}
}

func TestHermesMockTargetStaysInsideWorkdir(t *testing.T) {
	t.Parallel()
	for _, tc := range []struct{ name, workdir, want string }{
		{"a..b.txt", "/tmp/e2e-repo-1", "/tmp/e2e-repo-1/a..b.txt"},
		{"docs/./notes.txt", "/tmp/e2e-repo-1", "/tmp/e2e-repo-1/docs/notes.txt"},
		{"/tmp/e2e-repo-1/sub/c.txt", "/tmp/e2e-repo-1", "/tmp/e2e-repo-1/sub/c.txt"},
	} {
		got, ok := hermesMockTarget(tc.name, tc.workdir)
		assert.True(t, ok, tc.name)
		assert.Equal(t, tc.want, got, tc.name)
	}
	for _, tc := range []struct{ name, workdir string }{
		{"../a.txt", "/tmp/e2e-repo-1"},
		{"sub/../../a.txt", "/tmp/e2e-repo-1"},
		{"/tmp/e2e-repo-10/a.txt", "/tmp/e2e-repo-1"},
		{"/tmp/e2e-repo-1/../a.txt", "/tmp/e2e-repo-1"},
		{"/tmp/e2e-repo-1/a.txt", ""},
	} {
		_, ok := hermesMockTarget(tc.name, tc.workdir)
		assert.False(t, ok, tc.name)
	}
}

func TestHermesMockReplyKeepsRelativePathWithoutReportedWorkdir(t *testing.T) {
	t.Parallel()
	req := hermesMockTestRequest(t, `{"messages":[
		{"role":"system","content":[{"type":"text","text":"No directory here."}]},
		{"role":"user","content":[{"type":"text","text":"Create a file called b.txt "},{"type":"text","text":"containing 'b'."}]}],
		"tools":[{"function":{"name":"write_file"}}]}`)
	reply := decideHermesMockReply(req)
	assert.Equal(t, map[string]string{"path": "b.txt", "content": "b"}, reply.ToolArgs)
}

func TestHermesMockHandlerServesCompletionsAndStreams(t *testing.T) {
	t.Parallel()
	server := httptest.NewServer(hermesMockHandler())
	t.Cleanup(server.Close)
	body := `{"model":"mock-model","messages":[
		{"role":"system","content":"Current working directory: /tmp/r"},
		{"role":"user","content":"Create a file called c.txt containing 'c'."}],
		"tools":[{"function":{"name":"write_file"}}]%s}`

	resp, err := http.Post(server.URL+"/v1/chat/completions", "application/json", strings.NewReader(strings.Replace(body, "%s", "", 1)))
	require.NoError(t, err)
	defer resp.Body.Close()
	require.Equal(t, http.StatusOK, resp.StatusCode)
	var completion struct {
		Choices []struct {
			Message struct {
				ToolCalls []struct {
					Function struct {
						Name      string `json:"name"`
						Arguments string `json:"arguments"`
					} `json:"function"`
				} `json:"tool_calls"`
			} `json:"message"`
			FinishReason string `json:"finish_reason"`
		} `json:"choices"`
	}
	require.NoError(t, json.NewDecoder(resp.Body).Decode(&completion))
	require.Len(t, completion.Choices, 1)
	assert.Equal(t, "tool_calls", completion.Choices[0].FinishReason)
	require.Len(t, completion.Choices[0].Message.ToolCalls, 1)
	assert.Equal(t, "write_file", completion.Choices[0].Message.ToolCalls[0].Function.Name)
	assert.JSONEq(t, `{"path":"/tmp/r/c.txt","content":"c"}`, completion.Choices[0].Message.ToolCalls[0].Function.Arguments)

	stream, err := http.Post(server.URL+"/v1/chat/completions", "application/json", strings.NewReader(strings.Replace(body, "%s", `,"stream":true`, 1)))
	require.NoError(t, err)
	defer stream.Body.Close()
	assert.Equal(t, "text/event-stream", stream.Header.Get("Content-Type"))
	var events []string
	scanner := bufio.NewScanner(stream.Body)
	for scanner.Scan() {
		if line, ok := strings.CutPrefix(scanner.Text(), "data: "); ok {
			events = append(events, line)
		}
	}
	require.NoError(t, scanner.Err())
	require.Len(t, events, 4)
	assert.Equal(t, "[DONE]", events[3])
	var first struct {
		Choices []struct {
			Delta struct {
				ToolCalls []struct {
					Index    *int   `json:"index"`
					ID       string `json:"id"`
					Function struct {
						Arguments string `json:"arguments"`
					} `json:"function"`
				} `json:"tool_calls"`
			} `json:"delta"`
		} `json:"choices"`
	}
	require.NoError(t, json.Unmarshal([]byte(events[0]), &first))
	require.Len(t, first.Choices, 1)
	require.Len(t, first.Choices[0].Delta.ToolCalls, 1)
	call := first.Choices[0].Delta.ToolCalls[0]
	require.NotNil(t, call.Index)
	assert.Equal(t, 0, *call.Index)
	assert.NotEmpty(t, call.ID)
	assert.JSONEq(t, `{"path":"/tmp/r/c.txt","content":"c"}`, call.Function.Arguments)
	assert.Contains(t, events[1], `"finish_reason":"tool_calls"`)

	models, err := http.Get(server.URL + "/v1/models")
	require.NoError(t, err)
	defer models.Body.Close()
	assert.Equal(t, http.StatusOK, models.StatusCode)
}

func TestPrepareHermesHomeMergesModelAndKeepsPlugins(t *testing.T) {
	t.Parallel()
	home := t.TempDir()
	config := filepath.Join(home, "config.yaml")
	require.NoError(t, os.WriteFile(config, []byte("plugins:\n  enabled:\n    - entire-observer\nmodel:\n  default: old\n"), 0o600))

	require.NoError(t, prepareHermesHome(home, "http://127.0.0.1:1/v1"))

	var got map[string]any
	data, err := os.ReadFile(config)
	require.NoError(t, err)
	require.NoError(t, yaml.Unmarshal(data, &got))
	assert.Equal(t, map[string]any{"enabled": []any{"entire-observer"}}, got["plugins"])
	assert.Equal(t, map[string]any{
		"provider": "custom", "base_url": "http://127.0.0.1:1/v1", "default": "mock-model",
		"api_key": "e2e-mock-model", "context_length": 131072,
	}, got["model"])
	assert.Equal(t, map[string]any{"shared_metrics": map[string]any{"enabled": false, "send": false, "offer_version": 2}}, got["telemetry"])
	assert.Equal(t, map[string]any{"allow_lazy_installs": false}, got["security"])
}

func TestPrepareHermesHomeKeepsExistingAnswersAndModel(t *testing.T) {
	t.Parallel()
	home := t.TempDir()
	config := filepath.Join(home, "config.yaml")
	original := "model:\n  provider: openrouter\ntelemetry:\n  shared_metrics:\n    enabled: true\n"
	require.NoError(t, os.WriteFile(config, []byte(original), 0o600))

	require.NoError(t, prepareHermesHome(home, ""))

	var got map[string]any
	data, err := os.ReadFile(config)
	require.NoError(t, err)
	require.NoError(t, yaml.Unmarshal(data, &got))
	assert.Equal(t, map[string]any{"provider": "openrouter"}, got["model"])
	assert.Equal(t, map[string]any{"shared_metrics": map[string]any{"enabled": true}}, got["telemetry"])
}

func TestPrepareHermesHomeFillsUnansweredKeysInExistingSections(t *testing.T) {
	t.Parallel()
	home := t.TempDir()
	config := filepath.Join(home, "config.yaml")
	original := "telemetry:\n  other: kept\n  shared_metrics: null\nsecurity:\n  redact: true\n"
	require.NoError(t, os.WriteFile(config, []byte(original), 0o600))

	require.NoError(t, prepareHermesHome(home, "http://127.0.0.1:1/v1"))

	var got map[string]any
	data, err := os.ReadFile(config)
	require.NoError(t, err)
	require.NoError(t, yaml.Unmarshal(data, &got))
	assert.Equal(t, map[string]any{
		"other":          "kept",
		"shared_metrics": map[string]any{"enabled": false, "send": false, "offer_version": 2},
	}, got["telemetry"])
	assert.Equal(t, map[string]any{"redact": true, "allow_lazy_installs": false}, got["security"])
}

func TestPrepareHermesHomeKeepsExplicitLazyInstallChoice(t *testing.T) {
	t.Parallel()
	home := t.TempDir()
	config := filepath.Join(home, "config.yaml")
	require.NoError(t, os.WriteFile(config, []byte("security:\n  allow_lazy_installs: true\ntelemetry: ~\n"), 0o600))

	require.NoError(t, prepareHermesHome(home, "http://127.0.0.1:1/v1"))

	var got map[string]any
	data, err := os.ReadFile(config)
	require.NoError(t, err)
	require.NoError(t, yaml.Unmarshal(data, &got))
	assert.Equal(t, map[string]any{"allow_lazy_installs": true}, got["security"])
	assert.Equal(t, map[string]any{"shared_metrics": map[string]any{"enabled": false, "send": false, "offer_version": 2}}, got["telemetry"])
}

func TestPrepareHermesHomeCreatesConfigAndRejectsNonMapping(t *testing.T) {
	t.Parallel()
	home := filepath.Join(t.TempDir(), "profile")
	require.NoError(t, prepareHermesHome(home, ""))
	data, err := os.ReadFile(filepath.Join(home, "config.yaml"))
	require.NoError(t, err)
	assert.Contains(t, string(data), "offer_version: 2")

	bad := t.TempDir()
	require.NoError(t, os.WriteFile(filepath.Join(bad, "config.yaml"), []byte("- a\n- b\n"), 0o600))
	require.Error(t, prepareHermesHome(bad, ""))

	badSection := t.TempDir()
	require.NoError(t, os.WriteFile(filepath.Join(badSection, "config.yaml"), []byte("telemetry: off\n"), 0o600))
	assert.Error(t, prepareHermesHome(badSection, ""))
}

func strconvQuote(s string) string {
	data, _ := json.Marshal(s)
	return string(data)
}
