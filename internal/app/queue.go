package app

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"time"
)

// queueModes maps a queueable workflow mode to its go_bridge.py subcommand.
// The queued payload is the exact JSON body the direct REST route accepts.
var queueModes = map[string]bool{
	"quantize": true, "lora-merge": true, "lora-compose": true, "lora-extract": true,
	"lora-normalize": true, "moss-lora-convert": true, "model-merge": true,
	"h3-prune": true, "h3-adapter-convert": true, "h3-diffusers-lora": true,
}

type QueueItem struct {
	ID         string          `json:"id"`
	Mode       string          `json:"mode"`
	Label      string          `json:"label"`
	Payload    json.RawMessage `json:"payload"`
	Status     string          `json:"status"` // pending|running|done|failed|stopped
	JobID      string          `json:"job_id,omitempty"`
	Error      string          `json:"error,omitempty"`
	StartedAt  *time.Time      `json:"started_at,omitempty"`
	FinishedAt *time.Time      `json:"finished_at,omitempty"`
}

type WorkQueue struct {
	mu      sync.Mutex
	items   []*QueueItem
	running bool
	cancel  context.CancelFunc
}

func (s *Server) queueSnapshot() (bool, []*QueueItem) {
	s.queue.mu.Lock()
	defer s.queue.mu.Unlock()
	items := make([]*QueueItem, len(s.queue.items))
	copy(items, s.queue.items)
	return s.queue.running, items
}

func (s *Server) handleQueueEnqueue(w http.ResponseWriter, r *http.Request) {
	var req struct {
		Mode    string          `json:"mode"`
		Label   string          `json:"label"`
		Payload json.RawMessage `json:"payload"`
	}
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	if !queueModes[req.Mode] {
		writeError(w, http.StatusBadRequest, "unknown queue mode: "+req.Mode)
		return
	}
	if len(req.Payload) == 0 {
		writeError(w, http.StatusBadRequest, "payload is required")
		return
	}
	var probe map[string]any
	if err := json.Unmarshal(req.Payload, &probe); err != nil {
		writeError(w, http.StatusBadRequest, "payload must be a JSON object")
		return
	}
	item := &QueueItem{ID: newID(), Mode: req.Mode, Label: req.Label, Payload: req.Payload, Status: "pending"}
	s.queue.mu.Lock()
	s.queue.items = append(s.queue.items, item)
	s.queue.mu.Unlock()
	writeJSON(w, item)
}

func (s *Server) handleQueueList(w http.ResponseWriter, r *http.Request) {
	running, items := s.queueSnapshot()
	writeJSON(w, map[string]any{"running": running, "items": items})
}

func (s *Server) handleQueueRun(w http.ResponseWriter, r *http.Request) {
	s.queue.mu.Lock()
	if s.queue.running {
		s.queue.mu.Unlock()
		writeError(w, http.StatusConflict, "queue is already running")
		return
	}
	hasPending := false
	for _, item := range s.queue.items {
		if item.Status == "pending" {
			hasPending = true
			break
		}
	}
	if !hasPending {
		s.queue.mu.Unlock()
		writeError(w, http.StatusBadRequest, "queue has no pending items")
		return
	}
	ctx, cancel := context.WithCancel(context.Background())
	s.queue.running = true
	s.queue.cancel = cancel
	s.queue.mu.Unlock()
	go s.runQueueLoop(ctx)
	writeJSON(w, map[string]bool{"running": true})
}

func (s *Server) handleQueueStop(w http.ResponseWriter, r *http.Request) {
	s.queue.mu.Lock()
	cancel := s.queue.cancel
	s.queue.mu.Unlock()
	if cancel != nil {
		cancel()
	}
	writeJSON(w, map[string]bool{"stopped": true})
}

func (s *Server) handleQueueDelete(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	s.queue.mu.Lock()
	defer s.queue.mu.Unlock()
	for i, item := range s.queue.items {
		if item.ID == id {
			if item.Status == "running" {
				writeError(w, http.StatusConflict, "cannot remove the running item; stop the queue first")
				return
			}
			s.queue.items = append(s.queue.items[:i], s.queue.items[i+1:]...)
			writeJSON(w, map[string]bool{"removed": true})
			return
		}
	}
	writeError(w, http.StatusNotFound, "queue item not found")
}

func (s *Server) handleQueueClear(w http.ResponseWriter, r *http.Request) {
	s.queue.mu.Lock()
	defer s.queue.mu.Unlock()
	kept := s.queue.items[:0]
	for _, item := range s.queue.items {
		if item.Status == "pending" || item.Status == "running" {
			kept = append(kept, item)
		}
	}
	s.queue.items = kept
	writeJSON(w, map[string]bool{"cleared": true})
}

func (s *Server) queueNext() *QueueItem {
	s.queue.mu.Lock()
	defer s.queue.mu.Unlock()
	for _, item := range s.queue.items {
		if item.Status == "pending" {
			now := time.Now()
			item.Status = "running"
			item.StartedAt = &now
			item.Error = ""
			return item
		}
	}
	return nil
}

func (s *Server) queueFinish(item *QueueItem, status, errMsg string) {
	s.queue.mu.Lock()
	defer s.queue.mu.Unlock()
	now := time.Now()
	item.Status = status
	item.FinishedAt = &now
	item.Error = errMsg
}

func (s *Server) queueSetRunning(running bool) {
	s.queue.mu.Lock()
	defer s.queue.mu.Unlock()
	s.queue.running = running
	s.queue.cancel = nil
}

func (s *Server) runQueueLoop(loopCtx context.Context) {
	for {
		item := s.queueNext()
		if item == nil {
			s.queueSetRunning(false)
			return
		}
		id := newID()
		ctx, cancel := context.WithCancel(loopCtx)
		job := &Job{ID: id, CreatedAt: time.Now(), Events: make(chan Event, 512), cancel: cancel, Status: "starting " + item.Mode}
		s.jobs.Add(job)
		s.queue.mu.Lock()
		item.JobID = job.ID
		s.queue.mu.Unlock()
		err := s.runQueueItem(ctx, job, item)
		status := "done"
		errMsg := ""
		switch {
		case loopCtx.Err() != nil:
			status = "stopped"
		case err != nil:
			status = "failed"
			errMsg = err.Error()
		default:
			if st := job.getStatus(); st != "" && !strings.HasPrefix(st, "finished") && st != "running" {
				status = "failed"
				errMsg = st
			}
		}
		s.queueFinish(item, status, errMsg)
		cancel()
		if loopCtx.Err() != nil {
			s.queueSetRunning(false)
			return
		}
	}
}

func (s *Server) runQueueItem(ctx context.Context, job *Job, item *QueueItem) error {
	defer close(job.Events)
	var common struct {
		OutputDir  string `json:"output_dir"`
		OutputPath string `json:"output_path"`
		ModelsDir  string `json:"models_dir"`
	}
	_ = json.Unmarshal(item.Payload, &common)
	stageDir := common.OutputDir
	if common.OutputPath != "" {
		stageDir = filepath.Dir(common.OutputPath)
	}
	if stageDir == "" {
		stageDir = common.ModelsDir
	}
	if stageDir == "" {
		stageDir = s.rootDir
	}
	if err := os.MkdirAll(stageDir, 0o755); err != nil {
		job.setStatus("failed")
		job.Emit(Event{Type: "error", Text: err.Error()})
		return errors.New(err.Error())
	}
	cmd := exec.CommandContext(ctx, s.python, filepath.Join(s.rootDir, "scripts", "go_bridge.py"), item.Mode, "--json", string(item.Payload))
	cmd.Dir = s.rootDir
	cmd.Env = s.commandEnv()
	job.Emit(Event{Type: "status", Status: fmt.Sprintf("queued: %s", item.Label)})
	if err := s.runH3Command(ctx, cmd, job, stageDir, common.OutputPath); err != nil {
		status := "failed"
		if ctx.Err() != nil {
			status = "stopped"
		}
		job.setStatus(status)
		job.Emit(Event{Type: "error", Text: err.Error()})
		job.Emit(Event{Type: "done", Status: status})
		return err
	}
	// A batch bridge may finish "finished with failures"; only fill in the
	// success status when the bridge did not report one itself.
	if st := job.getStatus(); st == "" || st == "running" || strings.HasPrefix(st, "starting") {
		job.setStatus("finished")
	}
	return nil
}
