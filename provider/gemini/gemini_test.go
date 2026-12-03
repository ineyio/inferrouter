package gemini

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	ir "github.com/ineyio/inferrouter"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestName(t *testing.T) {
	if New().Name() != "gemini" {
		t.Fatal("Name should be gemini")
	}
}

func TestSupportsModel(t *testing.T) {
	p := New()
	if !p.SupportsModel("gemini-2.0-flash") {
		t.Fatal("unfiltered should accept anything")
	}
	p = New(WithModels("gemini-2.0-flash"))
	if !p.SupportsModel("gemini-2.0-flash") {
		t.Fatal("should accept configured model")
	}
	if p.SupportsModel("gemini-1.5-pro") {
		t.Fatal("should reject non-configured model")
	}
}

func TestBuildRequestRoleRemap(t *testing.T) {
	p := New()
	temp := 0.2
	max := 128
	req, err := p.buildRequest(ir.ProviderRequest{
		Model: "gemini-2.0-flash",
		Messages: []ir.Message{
			{Role: "user", Content: "hi"},
			{Role: "assistant", Content: "yo"},
			{Role: "user", Content: "more"},
		},
		Temperature: &temp,
		MaxTokens:   &max,
		Stop:        []string{"END"},
	})
	require.NoError(t, err)
	if len(req.Contents) != 3 {
		t.Fatalf("contents len = %d", len(req.Contents))
	}
	if req.Contents[1].Role != "model" {
		t.Errorf("assistant should be remapped to model, got %q", req.Contents[1].Role)
	}
	if req.Contents[0].Role != "user" || req.Contents[2].Role != "user" {
		t.Errorf("user roles = %q, %q", req.Contents[0].Role, req.Contents[2].Role)
	}
	if req.Contents[1].Parts[0].Text != "yo" {
		t.Errorf("parts text = %q", req.Contents[1].Parts[0].Text)
	}
	if req.GenerationConfig == nil || *req.GenerationConfig.Temperature != 0.2 {
		t.Errorf("generationConfig = %+v", req.GenerationConfig)
	}
	if req.GenerationConfig.MaxOutputTokens == nil || *req.GenerationConfig.MaxOutputTokens != 128 {
		t.Errorf("maxOutputTokens = %+v", req.GenerationConfig.MaxOutputTokens)
	}
	if len(req.GenerationConfig.StopSequences) != 1 || req.GenerationConfig.StopSequences[0] != "END" {
		t.Errorf("stopSequences = %v", req.GenerationConfig.StopSequences)
	}
}

func TestBuildRequestNoGenerationConfig(t *testing.T) {
	p := New()
	req, err := p.buildRequest(ir.ProviderRequest{
		Messages: []ir.Message{{Role: "user", Content: "hi"}},
	})
	require.NoError(t, err)
	if req.GenerationConfig != nil {
		t.Errorf("generationConfig should be nil when no params set, got %+v", req.GenerationConfig)
	}
}

func TestChatCompletionHappyPath(t *testing.T) {
	var gotURL string
	var gotBody geminiRequest

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotURL = r.URL.String()
		if err := json.NewDecoder(r.Body).Decode(&gotBody); err != nil {
			t.Fatalf("decode: %v", err)
		}
		_, _ = w.Write([]byte(`{
			"candidates":[{"content":{"role":"model","parts":[{"text":"hello"}]},"finishReason":"STOP"}],
			"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":5,"totalTokenCount":15},
			"modelVersion":"gemini-2.0-flash-001"
		}`))
	}))
	defer srv.Close()

	p := New(WithBaseURL(srv.URL))
	resp, err := p.ChatCompletion(context.Background(), ir.ProviderRequest{
		Auth:     ir.Auth{APIKey: "test-key"},
		Model:    "gemini-2.0-flash",
		Messages: []ir.Message{{Role: "user", Content: "hi"}},
	})
	if err != nil {
		t.Fatalf("ChatCompletion: %v", err)
	}

	if !strings.Contains(gotURL, "/models/gemini-2.0-flash:generateContent") {
		t.Errorf("url = %q", gotURL)
	}
	if !strings.Contains(gotURL, "key=test-key") {
		t.Errorf("url should carry api key, got %q", gotURL)
	}
	if len(gotBody.Contents) != 1 || gotBody.Contents[0].Parts[0].Text != "hi" {
		t.Errorf("body = %+v", gotBody)
	}

	if resp.Content != "hello" {
		t.Errorf("content = %q", resp.Content)
	}
	if resp.FinishReason != "stop" {
		t.Errorf("finishReason = %q (should be lowercased)", resp.FinishReason)
	}
	// The model the response names, not the one requested: the two differ
	// here so that an echo of the request cannot pass.
	if resp.Model != "gemini-2.0-flash-001" {
		t.Errorf("model = %q, want the response's modelVersion", resp.Model)
	}
	if resp.Usage.PromptTokens != 10 || resp.Usage.CompletionTokens != 5 || resp.Usage.TotalTokens != 15 {
		t.Errorf("usage = %+v", resp.Usage)
	}
}

func TestChatCompletionEmptyCandidates(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(`{"candidates":[],"usageMetadata":{}}`))
	}))
	defer srv.Close()

	p := New(WithBaseURL(srv.URL))
	_, err := p.ChatCompletion(context.Background(), ir.ProviderRequest{
		Auth:     ir.Auth{APIKey: "k"},
		Model:    "m",
		Messages: []ir.Message{{Role: "user", Content: "hi"}},
	})
	if err == nil || !strings.Contains(err.Error(), "empty candidates") {
		t.Errorf("expected empty candidates error, got %v", err)
	}
}

func TestChatCompletionErrorMapping(t *testing.T) {
	cases := []struct {
		name   string
		status int
		want   error
	}{
		{"429", http.StatusTooManyRequests, ir.ErrRateLimited},
		{"401", http.StatusUnauthorized, ir.ErrAuthFailed},
		{"403", http.StatusForbidden, ir.ErrAuthFailed},
		{"400", http.StatusBadRequest, ir.ErrInvalidRequest},
		{"500", http.StatusInternalServerError, ir.ErrProviderUnavailable},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				http.Error(w, `{"error":"nope"}`, tc.status)
			}))
			defer srv.Close()

			p := New(WithBaseURL(srv.URL))
			_, err := p.ChatCompletion(context.Background(), ir.ProviderRequest{
				Auth:     ir.Auth{APIKey: "k"},
				Model:    "m",
				Messages: []ir.Message{{Role: "user", Content: "hi"}},
			})
			if !errors.Is(err, tc.want) {
				t.Errorf("err = %v, want Is=%v", err, tc.want)
			}
		})
	}
}

func TestChatCompletionNetworkError(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {}))
	srv.Close()

	p := New(WithBaseURL(srv.URL))
	_, err := p.ChatCompletion(context.Background(), ir.ProviderRequest{
		Auth:     ir.Auth{APIKey: "k"},
		Model:    "m",
		Messages: []ir.Message{{Role: "user", Content: "hi"}},
	})
	if !errors.Is(err, ir.ErrProviderUnavailable) {
		t.Errorf("err = %v, want ErrProviderUnavailable", err)
	}
}

func TestChatCompletionStreamHappyPath(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !strings.Contains(r.URL.String(), "streamGenerateContent") {
			t.Errorf("url = %q", r.URL.String())
		}
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"hel\"}]},\"finishReason\":\"\"}],\"usageMetadata\":{},\"modelVersion\":\"gemini-2.0-flash-001\"}\n\n"))
		_, _ = w.Write([]byte("data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"lo\"}]},\"finishReason\":\"STOP\"}],\"usageMetadata\":{\"promptTokenCount\":2,\"candidatesTokenCount\":3,\"totalTokenCount\":5},\"modelVersion\":\"gemini-2.0-flash-001\"}\n\n"))
	}))
	defer srv.Close()

	p := New(WithBaseURL(srv.URL))
	stream, err := p.ChatCompletionStream(context.Background(), ir.ProviderRequest{
		Auth:     ir.Auth{APIKey: "k"},
		Model:    "gemini-2.0-flash",
		Messages: []ir.Message{{Role: "user", Content: "hi"}},
	})
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	defer stream.Close()

	var chunks []ir.StreamChunk
	for {
		c, err := stream.Next()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			t.Fatalf("Next: %v", err)
		}
		chunks = append(chunks, c)
	}

	if len(chunks) != 2 {
		t.Fatalf("got %d chunks, want 2", len(chunks))
	}
	if chunks[0].Choices[0].Delta.Content != "hel" {
		t.Errorf("chunk0 content = %q", chunks[0].Choices[0].Delta.Content)
	}
	for i, c := range chunks {
		if c.Model != "gemini-2.0-flash-001" {
			t.Errorf("chunk%d model = %q, want the chunk's modelVersion, not the request model", i, c.Model)
		}
	}
	if chunks[1].Choices[0].FinishReason != "stop" {
		t.Errorf("chunk1 finish = %q (want lowercased)", chunks[1].Choices[0].FinishReason)
	}
	if chunks[1].Usage == nil || chunks[1].Usage.TotalTokens != 5 {
		t.Errorf("usage = %+v", chunks[1].Usage)
	}
}

func TestChatCompletionStreamToleratesMalformed(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte("data: {bad1\n\n"))
		_, _ = w.Write([]byte("data: {bad2\n\n"))
		_, _ = w.Write([]byte("data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"ok\"}]}}]}\n\n"))
	}))
	defer srv.Close()

	p := New(WithBaseURL(srv.URL))
	stream, err := p.ChatCompletionStream(context.Background(), ir.ProviderRequest{
		Auth:     ir.Auth{APIKey: "k"},
		Model:    "m",
		Messages: []ir.Message{{Role: "user", Content: "hi"}},
	})
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	defer stream.Close()

	c, err := stream.Next()
	if err != nil {
		t.Fatalf("Next: %v", err)
	}
	if c.Choices[0].Delta.Content != "ok" {
		t.Errorf("content = %q", c.Choices[0].Delta.Content)
	}
}

func TestChatCompletionStreamFailsOnPersistentMalformed(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte("data: {bad1\n\n"))
		_, _ = w.Write([]byte("data: {bad2\n\n"))
		_, _ = w.Write([]byte("data: {bad3\n\n"))
	}))
	defer srv.Close()

	p := New(WithBaseURL(srv.URL))
	stream, err := p.ChatCompletionStream(context.Background(), ir.ProviderRequest{
		Auth:     ir.Auth{APIKey: "k"},
		Model:    "m",
		Messages: []ir.Message{{Role: "user", Content: "hi"}},
	})
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	defer stream.Close()

	_, err = stream.Next()
	if err == nil || !strings.Contains(err.Error(), "malformed SSE") {
		t.Errorf("expected malformed SSE error, got %v", err)
	}
}

func TestChatCompletionStreamErrorStatus(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, "auth", http.StatusUnauthorized)
	}))
	defer srv.Close()

	p := New(WithBaseURL(srv.URL))
	_, err := p.ChatCompletionStream(context.Background(), ir.ProviderRequest{
		Auth:     ir.Auth{APIKey: "k"},
		Model:    "m",
		Messages: []ir.Message{{Role: "user", Content: "hi"}},
	})
	if !errors.Is(err, ir.ErrAuthFailed) {
		t.Errorf("err = %v, want ErrAuthFailed", err)
	}
}

// --- 429 handling (embed pacing, C.21) ---

// The typed rate-limit error replaced a fmt.Errorf wrapper. Its message must
// stay byte-for-byte what callers already log and match on, and it must still
// answer to the sentinel.
func TestRateLimitedError_PreservesLegacyText(t *testing.T) {
	body := `{"error":{"code":429,"message":"Quota exceeded"}}`
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusTooManyRequests)
		_, _ = w.Write([]byte(body))
	}))
	defer srv.Close()

	resp, err := http.Get(srv.URL)
	require.NoError(t, err)

	mapped := mapHTTPError(resp)
	require.Error(t, mapped)
	assert.ErrorIs(t, mapped, ir.ErrRateLimited)

	// The exact string the previous fmt.Errorf("%w: %s", …) produced.
	assert.Equal(t, "inferrouter: rate limited by provider: "+body, mapped.Error())
}

// Google states the delay in a header, in a google.rpc RetryInfo detail, or
// both — and the two can disagree. Under-waiting only earns another 429, so
// the longer one wins.
func TestParseRetryAfter(t *testing.T) {
	now := time.Date(2026, 9, 2, 10, 0, 0, 0, time.UTC)
	retryInfo := func(delay string) []byte {
		return []byte(`{"error":{"code":429,"details":[` +
			`{"@type":"type.googleapis.com/google.rpc.QuotaFailure"},` +
			`{"@type":"type.googleapis.com/google.rpc.RetryInfo","retryDelay":"` + delay + `"}]}}`)
	}

	tests := []struct {
		name   string
		header string
		body   []byte
		want   time.Duration
	}{
		{"nothing said", "", nil, 0},
		{"header in seconds", "12", nil, 12 * time.Second},
		{"header as http-date", now.Add(20 * time.Second).UTC().Format(http.TimeFormat), nil, 20 * time.Second},
		{"header in the past", now.Add(-time.Hour).UTC().Format(http.TimeFormat), nil, 0},
		{"body retry info", "", retryInfo("32s"), 32 * time.Second},
		{"both, body longer", "5", retryInfo("18s"), 18 * time.Second},
		{"both, header longer", "25", retryInfo("7s"), 25 * time.Second},
		{"over the cap", "600", nil, maxRetryAfter},
		{"unparseable header", "soon", nil, 0},
		{"truncated body", "", []byte(`{"error":{"details":[{"@type":"…RetryInfo","retry`), 0},
		{"no retry-info detail", "", []byte(`{"error":{"details":[{"@type":"…QuotaFailure"}]}}`), 0},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			h := http.Header{}
			if tc.header != "" {
				h.Set("Retry-After", tc.header)
			}
			assert.Equal(t, tc.want, parseRetryAfter(h, tc.body, now))
		})
	}
}

// The delay has to survive the trip through mapHTTPError, not just the parser.
func TestMapHTTPError_CarriesRetryAfter(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Retry-After", "9")
		w.WriteHeader(http.StatusTooManyRequests)
		_, _ = w.Write([]byte(`{"error":{"code":429}}`))
	}))
	defer srv.Close()

	resp, err := http.Get(srv.URL)
	require.NoError(t, err)

	var rateLimited *ir.RateLimitedError
	require.ErrorAs(t, mapHTTPError(resp), &rateLimited)
	assert.Equal(t, 9*time.Second, rateLimited.RetryAfter)
}

// RetryInfo sits at the tail of the body, past the old 1KB read limit. The
// message stays capped at the old size; only the parser sees the rest.
func TestMapHTTPError_FindsRetryInfoPastOneKilobyte(t *testing.T) {
	padding := strings.Repeat("x", 1500)
	body := `{"error":{"code":429,"message":"` + padding + `","details":[` +
		`{"@type":"type.googleapis.com/google.rpc.RetryInfo","retryDelay":"41s"}]}}`

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusTooManyRequests)
		_, _ = w.Write([]byte(body))
	}))
	defer srv.Close()

	resp, err := http.Get(srv.URL)
	require.NoError(t, err)

	var rateLimited *ir.RateLimitedError
	require.ErrorAs(t, mapHTTPError(resp), &rateLimited)
	assert.Equal(t, 41*time.Second, rateLimited.RetryAfter)
	assert.Len(t, rateLimited.Detail, errorDetailLimit)
}

// A leading run of system messages is the operator's frame, and Gemini keeps
// that frame in systemInstruction. The assertion is two-sided on purpose: the
// text must be ABSENT from contents and PRESENT in systemInstruction — "not in
// contents" alone is also true of a body that dropped it.
func TestBuildRequestLeadingSystemGoesToSystemInstruction(t *testing.T) {
	p := New()
	req, err := p.buildRequest(ir.ProviderRequest{
		Messages: []ir.Message{
			{Role: ir.RoleSystem, Content: "ты оператор"},
			{Role: ir.RoleSystem, Content: "отвечай по-русски"},
			{Role: ir.RoleUser, Content: "привет"},
			{Role: ir.RoleAssistant, Content: "здравствуйте"},
			{Role: ir.RoleUser, Content: "ещё"},
		},
	})
	require.NoError(t, err)

	require.NotNil(t, req.SystemInstruction, "the operator frame must reach systemInstruction")
	require.Len(t, req.SystemInstruction.Parts, 2, "both leading system messages are carried")
	assert.Equal(t, "ты оператор", req.SystemInstruction.Parts[0].Text)
	assert.Equal(t, "отвечай по-русски", req.SystemInstruction.Parts[1].Text)
	assert.Empty(t, req.SystemInstruction.Role, "systemInstruction has no role of its own")

	require.Len(t, req.Contents, 3, "only the conversation proper goes into contents")
	assert.Equal(t, "user", req.Contents[0].Role)
	assert.Equal(t, "model", req.Contents[1].Role)
	assert.Equal(t, "user", req.Contents[2].Role)

	raw, err := json.Marshal(req)
	require.NoError(t, err)
	assert.Contains(t, string(raw), `"systemInstruction"`)
	assert.NotContains(t, string(raw), `"role":"system"`)
	assert.NotContains(t, string(raw), `"role":""`, "an empty role is a value outside the field's vocabulary")
}

// The negative half, walked over the vocabulary itself rather than over three
// literals: whatever ir.Roles grows to, none of its values may appear as a
// contents[] role, because that field accepts only USER and MODEL.
func TestBuildRequestNeverEmitsSystemContentRole(t *testing.T) {
	p := New()
	for _, role := range ir.Roles {
		t.Run(role, func(t *testing.T) {
			// The role under test leads, so that the system case is accepted
			// rather than refused, and we observe where it landed.
			req, err := p.buildRequest(ir.ProviderRequest{
				Messages: []ir.Message{
					{Role: role, Content: "первое"},
					{Role: ir.RoleUser, Content: "второе"},
				},
			})
			require.NoError(t, err)
			for i, c := range req.Contents {
				assert.NotEqual(t, ir.RoleSystem, c.Role,
					"contents[%d] carries a role Gemini does not accept", i)
				assert.Contains(t, []string{"user", "model"}, c.Role,
					"contents[%d] role = %q", i, c.Role)
			}
		})
	}
}

// A system message after the conversation starts has no place in Gemini's
// body. It is refused here rather than by Google: the assertion counts calls,
// because "the error came back" is also true of a request that was sent and
// rejected — which is the behaviour this change exists to remove.
func TestChatCompletionRejectsMidDialogSystemWithoutCallingProvider(t *testing.T) {
	calls := 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls++
		w.Write([]byte(`{"candidates":[{"content":{"parts":[{"text":"ok"}]}}]}`))
	}))
	defer srv.Close()

	p := New(WithBaseURL(srv.URL))
	_, err := p.ChatCompletion(context.Background(), ir.ProviderRequest{
		Model: "gemini-3.5-flash-lite",
		Messages: []ir.Message{
			{Role: ir.RoleUser, Content: "привет"},
			{Role: ir.RoleSystem, Content: "теперь говори как пират"},
		},
	})
	require.Error(t, err)
	assert.ErrorIs(t, err, ir.ErrInvalidRequest)
	assert.False(t, ir.IsFatal(err), "a form refusal must not abort the ladder: the next step may carry it")
	assert.Equal(t, 0, calls, "the refusal must cost no call")

	// Same for the streaming entry point — it builds its own request.
	_, err = p.ChatCompletionStream(context.Background(), ir.ProviderRequest{
		Model: "gemini-3.5-flash-lite",
		Messages: []ir.Message{
			{Role: ir.RoleUser, Content: "привет"},
			{Role: ir.RoleSystem, Content: "теперь говори как пират"},
		},
	})
	require.Error(t, err)
	assert.ErrorIs(t, err, ir.ErrInvalidRequest)
	assert.Equal(t, 0, calls, "the streaming refusal must cost no call either")
}

// The positive twin of the test above. Without it, an adapter that refused
// every request would satisfy "zero calls" perfectly.
func TestChatCompletionAcceptsLeadingSystemAndCallsProviderOnce(t *testing.T) {
	calls := 0
	var gotBody geminiRequest
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls++
		json.NewDecoder(r.Body).Decode(&gotBody)
		w.Write([]byte(`{"candidates":[{"content":{"parts":[{"text":"ок"}]},"finishReason":"STOP"}]}`))
	}))
	defer srv.Close()

	p := New(WithBaseURL(srv.URL))
	resp, err := p.ChatCompletion(context.Background(), ir.ProviderRequest{
		Model: "gemini-3.5-flash-lite",
		Messages: []ir.Message{
			{Role: ir.RoleSystem, Content: "ты оператор"},
			{Role: ir.RoleUser, Content: "привет"},
		},
	})
	require.NoError(t, err)
	assert.Equal(t, 1, calls)
	assert.Equal(t, "ок", resp.Content)
	require.NotNil(t, gotBody.SystemInstruction, "the frame must survive the wire, not just buildRequest")
	assert.Equal(t, "ты оператор", gotBody.SystemInstruction.Parts[0].Text)
	require.Len(t, gotBody.Contents, 1)
	assert.Equal(t, "user", gotBody.Contents[0].Role)
}

// A system instruction with nothing to instruct on is not a request. Gemini
// answers an empty contents with a 400 of its own; this one costs no call.
func TestBuildRequestRejectsSystemOnlyConversation(t *testing.T) {
	p := New()
	_, err := p.buildRequest(ir.ProviderRequest{
		Messages: []ir.Message{{Role: ir.RoleSystem, Content: "ты оператор"}},
	})
	require.Error(t, err)
	assert.ErrorIs(t, err, ir.ErrInvalidRequest)
}

// A leading system message may carry parts rather than a string: the frame is
// built by the same buildParts as everything else, so media in it survives.
func TestBuildRequestLeadingSystemCarriesParts(t *testing.T) {
	p := New()
	req, err := p.buildRequest(ir.ProviderRequest{
		Messages: []ir.Message{
			{Role: ir.RoleSystem, Parts: []ir.Part{
				{Type: ir.PartText, Text: "рамка"},
				{Type: ir.PartImage, MIMEType: "image/png", Data: []byte{1, 2, 3}},
			}},
			{Role: ir.RoleUser, Content: "что это?"},
		},
	})
	require.NoError(t, err)
	require.NotNil(t, req.SystemInstruction)
	require.Len(t, req.SystemInstruction.Parts, 2)
	assert.Equal(t, "рамка", req.SystemInstruction.Parts[0].Text)
	require.NotNil(t, req.SystemInstruction.Parts[1].InlineData)
	assert.Equal(t, "image/png", req.SystemInstruction.Parts[1].InlineData.MIMEType)
}

// A response that does not name its model must not be credited to the one we
// asked for: an empty Model says "unknown", an echo would say "confirmed".
func TestChatCompletionModelEmptyWhenResponseOmitsIt(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(`{
			"candidates":[{"content":{"role":"model","parts":[{"text":"hello"}]},"finishReason":"STOP"}],
			"usageMetadata":{"promptTokenCount":1,"candidatesTokenCount":1,"totalTokenCount":2}
		}`))
	}))
	defer srv.Close()

	resp, err := New(WithBaseURL(srv.URL)).ChatCompletion(context.Background(), ir.ProviderRequest{
		Auth:     ir.Auth{APIKey: "k"},
		Model:    "gemini-2.0-flash",
		Messages: []ir.Message{{Role: "user", Content: "hi"}},
	})
	if err != nil {
		t.Fatalf("ChatCompletion: %v", err)
	}
	if resp.Model != "" {
		t.Errorf("model = %q, want empty: the response named none", resp.Model)
	}
}

func TestChatCompletionStreamModelEmptyWhenChunkOmitsIt(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"hi\"}]},\"finishReason\":\"STOP\"}]}\n\n"))
	}))
	defer srv.Close()

	stream, err := New(WithBaseURL(srv.URL)).ChatCompletionStream(context.Background(), ir.ProviderRequest{
		Auth:     ir.Auth{APIKey: "k"},
		Model:    "gemini-2.0-flash",
		Messages: []ir.Message{{Role: "user", Content: "hi"}},
	})
	if err != nil {
		t.Fatalf("stream: %v", err)
	}
	defer stream.Close()

	c, err := stream.Next()
	if err != nil {
		t.Fatalf("Next: %v", err)
	}
	if c.Model != "" {
		t.Errorf("chunk model = %q, want empty: the chunk named none", c.Model)
	}
}
