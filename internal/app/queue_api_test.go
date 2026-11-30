package app

import (
	"encoding/binary"
	"encoding/json"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// writeTinyLora builds a minimal safetensors file with one kohya-style WAN
// LoRA pair, enough for lora-normalize dry runs.
func writeTinyLora(t *testing.T, path string) {
	t.Helper()
	downKey := "lora_unet_blocks_0_attn_to_q.lora_down.weight"
	upKey := "lora_unet_blocks_0_attn_to_q.lora_up.weight"
	header := map[string]any{
		downKey: map[string]any{"dtype": "F32", "shape": []int{4, 16}, "data_offsets": []int{0, 256}},
		upKey:   map[string]any{"dtype": "F32", "shape": []int{16, 4}, "data_offsets": []int{256, 512}},
	}
	body, err := json.Marshal(header)
	if err != nil {
		t.Fatal(err)
	}
	// Pad the header to an 8-byte boundary like real writers do.
	for len(body)%8 != 0 {
		body = append(body, ' ')
	}
	file := make([]byte, 8+len(body)+512)
	binary.LittleEndian.PutUint64(file, uint64(len(body)))
	copy(file[8:], body)
	if err := os.WriteFile(path, file, 0o600); err != nil {
		t.Fatal(err)
	}
}

func queueGet(t *testing.T, s *Server) map[string]any {
	t.Helper()
	r := httptest.NewRecorder()
	s.http.Handler.ServeHTTP(r, httptest.NewRequest("GET", "/api/queue", nil))
	if r.Code != 200 {
		t.Fatalf("queue list status=%d body=%s", r.Code, r.Body.String())
	}
	var out map[string]any
	if err := json.Unmarshal(r.Body.Bytes(), &out); err != nil {
		t.Fatal(err)
	}
	return out
}

func TestQueueEnqueueValidation(t *testing.T) {
	s, err := NewServer()
	if err != nil {
		t.Fatal(err)
	}
	for name, body := range map[string]string{
		"unknown mode": `{"mode":"warp-drive","payload":{}}`,
		"no payload":   `{"mode":"lora-normalize"}`,
		"bad json":     `{`,
	} {
		r := httptest.NewRecorder()
		s.http.Handler.ServeHTTP(r, httptest.NewRequest("POST", "/api/queue", strings.NewReader(body)))
		if r.Code != 400 {
			t.Fatalf("%s accepted: status=%d", name, r.Code)
		}
	}
}

func TestQueueRunNormalizeBatchWithReport(t *testing.T) {
	root, err := filepath.Abs("../..")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(root, ".venv", "bin", "python")); err != nil {
		t.Skip("repository python environment unavailable")
	}
	s, err := NewServer()
	if err != nil {
		t.Fatal(err)
	}
	s.rootDir = root
	s.python = filepath.Join(root, ".venv", "bin", "python")
	s.queue = &WorkQueue{}
	dir := t.TempDir()
	good := filepath.Join(dir, "good.safetensors")
	writeTinyLora(t, good)
	bad := filepath.Join(dir, "bad.safetensors")
	os.WriteFile(bad, []byte("not a safetensors file"), 0o600)

	enqueue := func(payload string) string {
		r := httptest.NewRecorder()
		body := `{"mode":"lora-normalize","label":"Normalize test","payload":` + payload + `}`
		s.http.Handler.ServeHTTP(r, httptest.NewRequest("POST", "/api/queue", strings.NewReader(body)))
		if r.Code != 200 {
			t.Fatalf("enqueue status=%d body=%s", r.Code, r.Body.String())
		}
		var item QueueItem
		json.Unmarshal(r.Body.Bytes(), &item)
		return item.ID
	}
	enqueue(`{"input_path":"` + filepath.ToSlash(good) + `","output_dir":"` + filepath.ToSlash(dir) + `","output_name":"out.safetensors","architecture":"WAN 2.2","dry_run":true}`)
	enqueue(`{"input_path":"` + filepath.ToSlash(bad) + `","output_dir":"` + filepath.ToSlash(dir) + `","architecture":"WAN 2.2","dry_run":true}`)

	r := httptest.NewRecorder()
	s.http.Handler.ServeHTTP(r, httptest.NewRequest("POST", "/api/queue/run", nil))
	if r.Code != 200 {
		t.Fatalf("run status=%d body=%s", r.Code, r.Body.String())
	}

	deadline := time.Now().Add(180 * time.Second)
	var items []any
	for time.Now().Before(deadline) {
		snap := queueGet(t, s)
		if running, _ := snap["running"].(bool); !running {
			items, _ = snap["items"].([]any)
			break
		}
		time.Sleep(500 * time.Millisecond)
	}
	if len(items) != 2 {
		t.Fatalf("expected 2 items, got %#v", items)
	}
	first, second := items[0].(map[string]any), items[1].(map[string]any)
	if first["status"] != "done" {
		t.Fatalf("good item status=%v error=%v", first["status"], first["error"])
	}
	if second["status"] != "failed" {
		t.Fatalf("bad item status=%v (failure must not kill the queue)", second["status"])
	}
	if second["error"] == "" {
		t.Fatal("failed item lacks an error message")
	}

	// The report endpoint retains the full event log of the item's job.
	jobID, _ := first["job_id"].(string)
	if jobID == "" {
		t.Fatal("done item missing job_id")
	}
	r = httptest.NewRecorder()
	s.http.Handler.ServeHTTP(r, httptest.NewRequest("GET", "/api/jobs/"+jobID+"/log", nil))
	if r.Code != 200 {
		t.Fatalf("job log status=%d", r.Code)
	}
	var log struct {
		Status string  `json:"status"`
		Events []Event `json:"events"`
	}
	if err := json.Unmarshal(r.Body.Bytes(), &log); err != nil {
		t.Fatal(err)
	}
	if len(log.Events) == 0 {
		t.Fatal("job log empty")
	}
	foundPlan := false
	foundItem := false
	for _, ev := range log.Events {
		if strings.Contains(ev.Text, "normalize plan") {
			foundPlan = true
		}
		if ev.Type == "item_start" && ev.Data != nil {
			foundItem = true
		}
	}
	if !foundPlan || !foundItem {
		t.Fatalf("retained log missing plan=%v item_start=%v", foundPlan, foundItem)
	}

	// Clear removes finished items, keeps pending/running ones.
	r = httptest.NewRecorder()
	s.http.Handler.ServeHTTP(r, httptest.NewRequest("POST", "/api/queue/clear", nil))
	snap := queueGet(t, s)
	if list, _ := snap["items"].([]any); len(list) != 0 {
		t.Fatalf("clear left %d items", len(list))
	}
}

func TestQueueDeletePending(t *testing.T) {
	s, err := NewServer()
	if err != nil {
		t.Fatal(err)
	}
	s.queue = &WorkQueue{}
	r := httptest.NewRecorder()
	s.http.Handler.ServeHTTP(r, httptest.NewRequest("POST", "/api/queue", strings.NewReader(`{"mode":"lora-normalize","label":"x","payload":{"input_path":"/tmp/x.safetensors","dry_run":true}}`)))
	var item QueueItem
	json.Unmarshal(r.Body.Bytes(), &item)
	r = httptest.NewRecorder()
	s.http.Handler.ServeHTTP(r, httptest.NewRequest("DELETE", "/api/queue/items/"+item.ID, nil))
	if r.Code != 200 {
		t.Fatalf("delete status=%d", r.Code)
	}
	if list, _ := queueGet(t, s)["items"].([]any); len(list) != 0 {
		t.Fatal("item not removed")
	}
}
