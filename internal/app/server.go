package app

import (
	"bufio"
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"runtime/debug"
	"sort"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"
)

// Server is the HTTP server.
type Server struct {
	rootDir   string
	modelsDir string
	python    string
	version   string // SHA-256 prefix of the running binary
	http      *http.Server
	jobs      *JobStore
	queue     *WorkQueue
}

func NewServer() (*Server, error) {
	root, err := os.Getwd()
	if err != nil {
		return nil, err
	}
	models := ""
	if envModels := os.Getenv("DASIWA_MODELS_DIR"); envModels != "" {
		models = cleanPath(envModels, root)
	} else if home, err := os.UserHomeDir(); err == nil && home != "" {
		models = home
	} else {
		models = filepath.Join(root, "models")
	}
	_ = os.MkdirAll(models, 0o755)
	_ = os.MkdirAll(filepath.Join(root, "logs"), 0o755)

	py := filepath.Join(root, ".venv", "bin", "python")
	if _, err := os.Stat(py); err != nil {
		py = "python3"
	}

	s := &Server{
		rootDir:   root,
		modelsDir: models,
		python:    py,
		jobs:      NewJobStore(),
		queue:     &WorkQueue{},
	}

	s.version = computeBinaryHash()

	mux := http.NewServeMux()
	mux.HandleFunc("GET /api/ping", s.handlePing)
	mux.HandleFunc("GET /api/config", s.handleConfig)
	mux.HandleFunc("GET /api/system", s.handleSystem)
	mux.HandleFunc("GET /api/browse", s.handleBrowse)
	mux.HandleFunc("GET /api/search", s.handleSearch)
	mux.HandleFunc("GET /api/inspect", s.handleInspect)
	mux.HandleFunc("GET /api/metadata-preview", s.handleMetadataPreview)
	mux.HandleFunc("POST /api/metadata/read", s.handleMetadataRead)
	mux.HandleFunc("POST /api/metadata/inject", s.handleMetadataInject)
	mux.HandleFunc("POST /api/quantize", s.handleQuantize)
	mux.HandleFunc("POST /api/lora/merge", s.handleLoraMerge)
	mux.HandleFunc("POST /api/lora/compose", s.handleLoraCompose)
	mux.HandleFunc("POST /api/lora/extract", s.handleLoraExtract)
	mux.HandleFunc("GET /api/lora/extract/blocks", s.handleExtractBlocks)
	mux.HandleFunc("POST /api/model-merge", s.handleModelMerge)
	mux.HandleFunc("POST /api/h3/prune", s.handleH3Prune)
	mux.HandleFunc("POST /api/h3/adapter-convert", s.handleH3AdapterConvert)
	mux.HandleFunc("POST /api/h3/diffusers-lora", s.handleH3DiffusersLora)
	mux.HandleFunc("POST /api/moss/convert-lora", s.handleMossLoraConvert)
	mux.HandleFunc("POST /api/queue", s.handleQueueEnqueue)
	mux.HandleFunc("GET /api/queue", s.handleQueueList)
	mux.HandleFunc("POST /api/queue/run", s.handleQueueRun)
	mux.HandleFunc("POST /api/queue/stop", s.handleQueueStop)
	mux.HandleFunc("POST /api/queue/clear", s.handleQueueClear)
	mux.HandleFunc("DELETE /api/queue/items/{id}", s.handleQueueDelete)
	mux.HandleFunc("POST /api/lora/normalize", s.handleLoraNormalize)
	mux.HandleFunc("POST /api/update", s.handleUpdate)
	mux.HandleFunc("POST /api/memory/clean", s.handleMemoryClean)
	mux.HandleFunc("GET /api/jobs/{id}/events", s.handleJobEvents)
	mux.HandleFunc("GET /api/jobs/{id}/log", s.handleJobLog)
	mux.HandleFunc("POST /api/jobs/{id}/stop", s.handleJobStop)
	mux.HandleFunc("GET /api/jobs/{id}/summary", s.handleJobSummary)
	mux.HandleFunc("GET /api/watermark", s.handleWatermarkStatus)
	mux.HandleFunc("POST /api/tools/scan", s.handleScan)
	mux.HandleFunc("POST /api/tools/audit", s.handleAudit)
	mux.HandleFunc("POST /api/shutdown", s.handleShutdown)
	mux.Handle("/", noCache(http.FileServer(http.Dir(filepath.Join(root, "web")))))

	s.http = &http.Server{
		Addr:              "127.0.0.1:7878",
		Handler:           logRequests(mux),
		ReadHeaderTimeout: 30 * time.Second, // SSE long-poll needs more than default 10s for large model processing
	}
	return s, nil
}

func (s *Server) Addr() string {
	return "http://" + s.http.Addr
}

func (s *Server) ListenAndServe() error {
	return s.http.ListenAndServe()
}

func logRequests(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		next.ServeHTTP(w, r)
	})
}

func noCache(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Cache-Control", "no-store")
		next.ServeHTTP(w, r)
	})
}

func writeJSON(w http.ResponseWriter, v any) {
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(v)
}

func writeError(w http.ResponseWriter, code int, msg string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	_ = json.NewEncoder(w).Encode(map[string]string{"error": msg})
}

// handlePing is a lightweight health-check endpoint for the UI status dot.
func (s *Server) handlePing(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, map[string]string{"status": "ok"})
}

// quantCapability is the single source of truth for architecture and strategy
// compatibility. An empty architecture list means the format is architecture-agnostic.
type quantCapability struct {
	Architectures []string `json:"architectures,omitempty"`
	Strategies    []string `json:"strategies"`
}

var quantCapabilities = map[string]quantCapability{
	"FP8":                           {Strategies: []string{"Optimizer-driven", "Simple"}},
	"NVFP4":                         {Strategies: []string{"Optimizer-driven", "Simple"}},
	"NVFP4 HQ":                      {Architectures: []string{"MiniMax H3"}, Strategies: []string{"Optimizer-driven", "Simple"}},
	"MXFP8":                         {Strategies: []string{"Optimizer-driven", "Simple"}},
	"Hybrid MXFP8":                  {Strategies: []string{"Optimizer-driven", "Simple"}},
	"INT8 Tensor-wise":              {Strategies: []string{"Optimizer-driven", "Simple"}},
	"INT8 Row-wise ConvRot Runtime": {Strategies: []string{"Optimizer-driven", "Simple"}},
	"INT4 ConvRot Runtime":          {Architectures: []string{"WAN 2.2", "LTX-2.3", "LTX-2.5", "Krea 2", "MiniMax H3"}, Strategies: []string{"Simple"}},
	"W4A8":                          {Architectures: []string{"MiniMax H3"}, Strategies: []string{"Simple"}},
	"W6A8":                          {Architectures: []string{"MiniMax H3"}, Strategies: []string{"Simple"}},
	"GGUF_F32":                      {Strategies: []string{"Optimizer-driven", "Simple"}},
	"GGUF_BF16":                     {Strategies: []string{"Optimizer-driven", "Simple"}},
	"GGUF_F16":                      {Strategies: []string{"Optimizer-driven", "Simple"}},
	"GGUF_Q8_0":                     {Strategies: []string{"Optimizer-driven", "Simple"}},
	"GGUF_Q6_K":                     {Strategies: []string{"Optimizer-driven", "Simple"}},
	"GGUF_Q5_K":                     {Strategies: []string{"Optimizer-driven", "Simple"}},
	"GGUF_Q4_K":                     {Strategies: []string{"Optimizer-driven", "Simple"}},
	"GGUF_Q3_K":                     {Strategies: []string{"Optimizer-driven", "Simple"}},
	"GGUF_Q2_K":                     {Strategies: []string{"Optimizer-driven", "Simple"}},
}

func containsString(values []string, value string) bool {
	for _, candidate := range values {
		if candidate == value {
			return true
		}
	}
	return false
}

func formatSupportedFor(format, architecture string) bool {
	capability, ok := quantCapabilities[format]
	if !ok {
		return false
	}
	if len(capability.Architectures) == 0 {
		return true
	}
	return containsString(capability.Architectures, architecture)
}

func quantCapabilityAllows(format, architecture, strategy string) bool {
	capability, ok := quantCapabilities[format]
	if !ok || !containsString(capability.Strategies, strategy) {
		return false
	}
	return formatSupportedFor(format, architecture)
}

func legacyFormatSupport() map[string][]string {
	support := make(map[string][]string)
	for format, capability := range quantCapabilities {
		if len(capability.Architectures) > 0 {
			support[format] = capability.Architectures
		}
	}
	return support
}

func (s *Server) handleConfig(w http.ResponseWriter, r *http.Request) {
	capabilities := map[string]any{"h3_ctq": map[string]any{"supported": false, "detail": "Unable to verify installed converter"}}
	ctx, cancel := context.WithTimeout(r.Context(), 15*time.Second)
	defer cancel()
	if out, err := s.runBridge(ctx, "capabilities"); err == nil {
		var verified map[string]any
		if json.Unmarshal(out, &verified) == nil && verified["h3_ctq"] != nil {
			capabilities = verified
		}
	}
	writeJSON(w, map[string]any{
		"h3_ctq":             capabilities["h3_ctq"],
		"output_dir":         s.modelsDir,
		"version":            s.version,
		"root_dir":           s.rootDir,
		"models_dir":         s.modelsDir,
		"format_support":     legacyFormatSupport(),
		"quant_capabilities": quantCapabilities,
		"architectures": []string{
			"Not set", "WAN 2.2", "LTX-2.3", "LTX-2.5", "Krea 2", "MiniMax H3", "MOSS Image", "Hunyuan Video", "Flux.2",
			"Qwen Image", "Z-Image", "Z-Image Refiner", "Anima", "Radiance",
			"Distillation Large", "Distillation Small", "NeRF Large", "NeRF Small",
			"T5-XXL", "Qwen 3.5", "Mistral", "Visual", "Generic Text",
		},
		"formats": []map[string]string{
			{"label": "FP8", "value": "FP8"},
			{"label": "NVFP4", "value": "NVFP4"},
			{"label": "NVFP4 HQ (H3 mixed profile)", "value": "NVFP4 HQ"},
			{"label": "MXFP8", "value": "MXFP8"},
			{"label": "Hybrid MXFP8", "value": "Hybrid MXFP8"},
			{"label": "INT8 Tensor-wise", "value": "INT8 Tensor-wise"},
			{"label": "INT8 Row-wise ConvRot (runtime)", "value": "INT8 Row-wise ConvRot Runtime"},
			{"label": "INT4 ConvRot (LTX/WAN/Krea/H3 experimental)", "value": "INT4 ConvRot Runtime"},
			{"label": "W4A8 asymmetric ConvRot (MiniMax H3)", "value": "W4A8"},
			{"label": "W6A8 ConvRot (MiniMax H3, group 32)", "value": "W6A8"},
			{"label": "GGUF F32", "value": "GGUF_F32"},
			{"label": "GGUF BF16", "value": "GGUF_BF16"},
			{"label": "GGUF F16", "value": "GGUF_F16"},
			{"label": "GGUF Q8_0", "value": "GGUF_Q8_0"},
			{"label": "GGUF Q6_K", "value": "GGUF_Q6_K"},
			{"label": "GGUF Q5_K", "value": "GGUF_Q5_K"},
			{"label": "GGUF Q4_K", "value": "GGUF_Q4_K"},
			{"label": "GGUF Q3_K", "value": "GGUF_Q3_K"},
			{"label": "GGUF Q2_K", "value": "GGUF_Q2_K"},
		},
	})
}

type browserItem struct {
	Name       string `json:"name"`
	Path       string `json:"path"`
	IsDir      bool   `json:"is_dir"`
	IsSymlink  bool   `json:"is_symlink,omitempty"`
	Size       int64  `json:"size"`
	ModifiedAt string `json:"modified_at"`
}

func (s *Server) handleBrowse(w http.ResponseWriter, r *http.Request) {
	path := expandBrowsePath(r.URL.Query().Get("path"), s.modelsDir)
	entries, err := os.ReadDir(path)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	items := make([]browserItem, 0, len(entries))
	for _, e := range entries {
		if strings.HasPrefix(e.Name(), ".") {
			continue
		}
		fullPath := filepath.Join(path, e.Name())
		info, err := e.Info()
		if e.Type()&os.ModeSymlink != 0 {
			info, err = os.Stat(fullPath) // DirEntry.Info uses Lstat for symlinks.
		}
		if err != nil {
			continue // broken or unreadable symlink
		}
		if !info.IsDir() && !isModelFile(e.Name()) {
			continue
		}
		items = append(items, browserItem{
			Name:       e.Name(),
			Path:       fullPath,
			IsDir:      info.IsDir(),
			IsSymlink:  e.Type()&os.ModeSymlink != 0,
			Size:       fileSize(info),
			ModifiedAt: info.ModTime().UTC().Format(time.RFC3339),
		})
	}
	sort.Slice(items, func(i, j int) bool {
		if items[i].IsDir != items[j].IsDir {
			return items[i].IsDir
		}
		return strings.ToLower(items[i].Name) < strings.ToLower(items[j].Name)
	})
	parent := filepath.Dir(path)
	writeJSON(w, map[string]any{"path": path, "parent": parent, "items": items})
}

func fileSize(info os.FileInfo) int64 {
	if info.IsDir() {
		return 0
	}
	return info.Size()
}

func (s *Server) handleSearch(w http.ResponseWriter, r *http.Request) {
	path := cleanPath(r.URL.Query().Get("path"), s.modelsDir)
	query := strings.TrimSpace(r.URL.Query().Get("q"))
	if query == "" {
		writeJSON(w, map[string]any{"path": path, "query": "", "items": []browserItem{}})
		return
	}
	queryLower := strings.ToLower(query)
	var results []browserItem
	visited := make(map[string]bool)
	var walk func(string)
	walk = func(dir string) {
		real, err := filepath.EvalSymlinks(dir)
		if err != nil || visited[real] {
			return
		}
		visited[real] = true
		entries, err := os.ReadDir(dir)
		if err != nil {
			return // skip inaccessible directories
		}
		for _, entry := range entries {
			name := entry.Name()
			if strings.HasPrefix(name, ".") {
				continue
			}
			fp := filepath.Join(dir, name)
			info, err := entry.Info()
			isSymlink := entry.Type()&os.ModeSymlink != 0
			if isSymlink {
				info, err = os.Stat(fp)
			}
			if err != nil {
				continue
			}
			if info.IsDir() {
				walk(fp)
				continue
			}
			if !isModelFile(name) || !strings.Contains(strings.ToLower(name), queryLower) {
				continue
			}
			results = append(results, browserItem{
				Name:       name,
				Path:       fp,
				IsSymlink:  isSymlink,
				Size:       info.Size(),
				ModifiedAt: info.ModTime().UTC().Format(time.RFC3339),
			})
		}
	}
	walk(path)
	sort.Slice(results, func(i, j int) bool {
		return strings.ToLower(results[i].Name) < strings.ToLower(results[j].Name)
	})
	writeJSON(w, map[string]any{"path": path, "query": query, "items": results})
}

func isModelFile(path string) bool {
	ext := strings.ToLower(filepath.Ext(path))
	switch ext {
	case ".safetensors", ".gguf", ".ckpt", ".pt", ".bin", ".tmp":
		return true
	default:
		return false
	}
}

func cleanPath(value, fallback string) string {
	value = expandBrowsePath(value, fallback)
	if real, err := filepath.EvalSymlinks(value); err == nil {
		value = real
	}
	return value
}

// Keep the selected symlink spelling in the browser so "Up" returns to its parent.
func expandBrowsePath(value, fallback string) string {
	if value == "" {
		value = fallback
	}
	value = os.ExpandEnv(value)
	if strings.HasPrefix(value, "~") {
		if home, err := os.UserHomeDir(); err == nil {
			value = filepath.Join(home, strings.TrimPrefix(value, "~"))
		}
	}
	if abs, err := filepath.Abs(value); err == nil {
		value = abs
	}
	return value
}

func (s *Server) runBridge(ctx context.Context, args ...string) ([]byte, error) {
	cmdArgs := append([]string{filepath.Join(s.rootDir, "scripts", "go_bridge.py")}, args...)
	cmd := exec.CommandContext(ctx, s.python, cmdArgs...)
	cmd.Dir = s.rootDir
	cmd.Env = s.commandEnv()
	out, err := cmd.CombinedOutput()
	if err != nil {
		return out, fmt.Errorf("%w: %s", err, strings.TrimSpace(string(out)))
	}
	return out, nil
}

func (s *Server) commandEnv() []string {
	env := os.Environ()
	venv := filepath.Join(s.rootDir, ".venv")
	venvBin := filepath.Join(venv, "bin")
	if info, err := os.Stat(venvBin); err == nil && info.IsDir() {
		env = setEnv(env, "VIRTUAL_ENV", venv)
		env = prependPath(env, venvBin)
	}
	env = setEnv(env, "PYTHONUNBUFFERED", "1")
	return env
}

func setEnv(env []string, key, value string) []string {
	prefix := key + "="
	for i, item := range env {
		if strings.HasPrefix(item, prefix) {
			env[i] = prefix + value
			return env
		}
	}
	return append(env, prefix+value)
}

func prependPath(env []string, value string) []string {
	const key = "PATH"
	prefix := key + "="
	for i, item := range env {
		if strings.HasPrefix(item, prefix) {
			current := strings.TrimPrefix(item, prefix)
			for _, part := range filepath.SplitList(current) {
				if part == value {
					return env
				}
			}
			env[i] = prefix + value + string(os.PathListSeparator) + current
			return env
		}
	}
	return append(env, prefix+value)
}

func (s *Server) handleInspect(w http.ResponseWriter, r *http.Request) {
	path := cleanPath(r.URL.Query().Get("path"), s.modelsDir)
	out, err := s.runBridge(r.Context(), "inspect", path)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	w.Header().Set("Content-Type", "application/json")
	_, _ = w.Write(out)
}

func (s *Server) handleMetadataPreview(w http.ResponseWriter, r *http.Request) {
	args := []string{
		"metadata",
		"--name", r.URL.Query().Get("name"),
		"--architecture", r.URL.Query().Get("architecture"),
	}
	if r.URL.Query().Get("full") == "true" {
		args = append(args, "--full")
	}
	out, err := s.runBridge(r.Context(), args...)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	w.Header().Set("Content-Type", "application/json")
	_, _ = w.Write(out)
}

func (s *Server) handleMetadataRead(w http.ResponseWriter, r *http.Request) {
	var in struct {
		Path string `json:"path"`
	}
	_ = json.NewDecoder(r.Body).Decode(&in)
	if in.Path == "" {
		writeError(w, http.StatusBadRequest, "source path is required")
		return
	}
	out, err := s.runBridge(r.Context(), "read-metadata-path", cleanPath(in.Path, s.modelsDir))
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	w.Header().Set("Content-Type", "application/json")
	_, _ = w.Write(out)
}

func (s *Server) handleMetadataInject(w http.ResponseWriter, r *http.Request) {
	var in struct {
		Path     string `json:"path"`
		Metadata string `json:"metadata"`
	}
	_ = json.NewDecoder(r.Body).Decode(&in)
	if in.Path == "" || in.Metadata == "" {
		writeError(w, http.StatusBadRequest, "source path and metadata JSON are required")
		return
	}
	payload, _ := json.Marshal(map[string]string{
		"path":     cleanPath(in.Path, s.modelsDir),
		"metadata": in.Metadata,
	})
	out, err := s.runBridge(r.Context(), "inject-metadata-path", "--json", string(payload))
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	w.Header().Set("Content-Type", "application/json")
	_, _ = w.Write(out)
}

type H3Request struct {
	BasePath         string  `json:"base_path"`
	ReferencePath    string  `json:"reference_path"`
	PrunedTargetPath string  `json:"pruned_target_path"`
	AdapterPath      string  `json:"adapter_path"`
	CheckpointPath   string  `json:"checkpoint_path"`
	CurvePath        string  `json:"curve_path"`
	Representation   string  `json:"representation"`
	Energy           float64 `json:"energy"`
	MaxRank          int     `json:"max_rank"`
	OutputPath       string  `json:"output_path"`
	OutputDir        string  `json:"output_dir"`
	OutputName       string  `json:"output_name"`
	Architecture     string  `json:"architecture"`
	FoldMode         string  `json:"fold_mode"`
	MergeDevice      string  `json:"merge_device"`
	CUDADevice       string  `json:"cuda_device"`
	VRAMHeadroomMB   int     `json:"vram_headroom_mb"`
	DryRun           bool    `json:"dry_run"`
}

func (s *Server) validateH3Request(req *H3Request, command string) error {
	if req.Architecture == "" {
		req.Architecture = "MiniMax H3"
	}
	if req.Architecture != "MiniMax H3" {
		return fmt.Errorf("H3 workflows require MiniMax H3")
	}
	if req.FoldMode == "" {
		req.FoldMode = "reference"
	}
	if req.FoldMode != "reference" && req.FoldMode != "independent" {
		return fmt.Errorf("fold_mode must be reference or independent")
	}
	var paths []*string
	if command != "h3-diffusers-lora" && (req.CheckpointPath != "" || req.CurvePath != "") {
		return fmt.Errorf("checkpoint/curve paths are only valid for Diffusers LoRA conversion")
	}
	switch command {
	case "h3-diffusers-lora":
		if req.AdapterPath == "" || req.BasePath != "" || req.ReferencePath != "" || req.PrunedTargetPath != "" {
			return fmt.Errorf("Diffusers LoRA conversion takes adapter_path plus optional checkpoint_path/curve_path only")
		}
		if req.CurvePath != "" && req.CheckpointPath == "" {
			return fmt.Errorf("curve branches require the target checkpoint")
		}
		if req.Representation == "" {
			req.Representation = "exact"
		}
		if req.Energy == 0 {
			req.Energy = 0.999
		}
		if (req.Representation != "exact" && req.Representation != "svd") || req.Energy < 0 || req.Energy > 1 || req.MaxRank < 0 {
			return fmt.Errorf("representation must be exact or svd, energy in (0, 1], max_rank >= 0")
		}
		paths = append(paths, &req.AdapterPath)
		for _, optional := range []*string{&req.CheckpointPath, &req.CurvePath} {
			if *optional != "" {
				paths = append(paths, optional)
			}
		}
	case "h3-adapter-convert":
		if req.BasePath == "" {
			return fmt.Errorf("full source checkpoint is required")
		}
		if req.FoldMode != "reference" || req.PrunedTargetPath == "" || req.AdapterPath == "" || req.ReferencePath != "" {
			return fmt.Errorf("conversion requires target and adapter, reference fold mode only")
		}
		paths = append(paths, &req.BasePath, &req.PrunedTargetPath, &req.AdapterPath)
	default:
		if req.BasePath == "" {
			return fmt.Errorf("full source checkpoint is required")
		}
		paths = append(paths, &req.BasePath)
		if req.AdapterPath != "" || req.PrunedTargetPath != "" {
			return fmt.Errorf("adapter/target paths are only valid for conversion")
		}
		if req.FoldMode == "reference" {
			if req.ReferencePath == "" {
				return fmt.Errorf("pruned reference is required")
			}
			paths = append(paths, &req.ReferencePath)
		} else if req.ReferencePath != "" {
			return fmt.Errorf("independent fold cannot use a reference")
		}
	}
	for _, path := range paths {
		*path = cleanPath(*path, s.modelsDir)
		stat, err := os.Stat(*path)
		if err != nil || !stat.Mode().IsRegular() || !strings.EqualFold(filepath.Ext(*path), ".safetensors") {
			return fmt.Errorf("input must be an existing safetensors file: %s", *path)
		}
	}
	if req.MergeDevice == "" {
		req.MergeDevice = "auto"
	}
	if !containsString([]string{"auto", "cpu", "cuda"}, req.MergeDevice) {
		return fmt.Errorf("merge_device must be auto, cpu or cuda")
	}
	if req.CUDADevice == "" {
		req.CUDADevice = "cuda:0"
	}
	if req.CUDADevice != "cuda" {
		if !strings.HasPrefix(req.CUDADevice, "cuda:") {
			return fmt.Errorf("invalid CUDA device")
		}
		n, err := strconv.Atoi(strings.TrimPrefix(req.CUDADevice, "cuda:"))
		if err != nil || n < 0 {
			return fmt.Errorf("invalid CUDA device")
		}
	}
	if req.VRAMHeadroomMB < 0 {
		return fmt.Errorf("VRAM headroom cannot be negative")
	}
	if req.VRAMHeadroomMB == 0 {
		req.VRAMHeadroomMB = 1024
	}
	if req.OutputDir == "" {
		req.OutputDir = filepath.Dir(*paths[0])
	}
	req.OutputDir = cleanPath(req.OutputDir, filepath.Dir(*paths[0]))
	if req.OutputName != "" && (filepath.Base(req.OutputName) != req.OutputName || strings.ContainsAny(req.OutputName, "/\\") || req.OutputName == "." || req.OutputName == "..") {
		return fmt.Errorf("output_name must be a filename, not a path")
	}
	if req.OutputPath == "" {
		if req.OutputName == "" {
			if req.DryRun {
				return nil
			}
			return fmt.Errorf("output_path or output_name is required")
		}
		name := req.OutputName
		if !strings.HasSuffix(strings.ToLower(name), ".safetensors") {
			name += ".safetensors"
		}
		req.OutputPath = filepath.Join(req.OutputDir, name)
	}
	req.OutputPath = cleanPath(req.OutputPath, req.OutputDir)
	if !strings.EqualFold(filepath.Ext(req.OutputPath), ".safetensors") {
		return fmt.Errorf("output must be safetensors")
	}
	if !req.DryRun {
		if _, err := os.Lstat(req.OutputPath); !os.IsNotExist(err) {
			return fmt.Errorf("output already exists or cannot be accessed")
		}
		if _, err := os.Lstat(recipePath(req.OutputPath)); !os.IsNotExist(err) {
			return fmt.Errorf("recipe destination already exists or cannot be accessed")
		}
	}
	parent, err := filepath.EvalSymlinks(filepath.Dir(req.OutputPath))
	if err != nil {
		return fmt.Errorf("output parent must exist")
	}
	output := filepath.Join(parent, filepath.Base(req.OutputPath))
	for _, path := range paths {
		input, err := filepath.EvalSymlinks(*path)
		if err != nil || input == output {
			return fmt.Errorf("output aliases an input")
		}
	}
	return nil
}

// runH3Command owns one exact private staging root. CommandContext may SIGKILL
// Python, so __exit__ is not a cleanup guarantee; remove only this root after Wait.
func (s *Server) runH3Command(ctx context.Context, cmd *exec.Cmd, job *Job, outputDir string, outputPaths ...string) error {
	stage, err := os.MkdirTemp(outputDir, ".h3_job_")
	if err != nil {
		return err
	}
	defer os.RemoveAll(stage)
	cmd.Env = append(cmd.Env, "DASIWA_H3_STAGE_DIR="+stage)
	err = streamCommand(ctx, cmd, job)
	if err != nil && len(outputPaths) > 0 && outputPaths[0] != "" {
		// A kill between the two hard links can leave a recipe or artifact. Only
		// unlink outputs proven to be links to this job's own staged inode.
		entries, _ := os.ReadDir(stage)
		for _, entry := range entries {
			if !entry.IsDir() || !strings.HasPrefix(entry.Name(), ".h3_stage_") {
				continue
			}
			for staged, target := range map[string]string{"recipe.txt": recipePath(outputPaths[0]), "artifact.safetensors": outputPaths[0]} {
				owned, e1 := os.Lstat(filepath.Join(stage, entry.Name(), staged))
				published, e2 := os.Lstat(target)
				if e1 == nil && e2 == nil && owned.Mode().IsRegular() && published.Mode().IsRegular() && os.SameFile(owned, published) {
					_ = os.Remove(target)
				}
			}
		}
	}
	return err
}

// normalizeInputs cleans the input_path/input_paths of the single-input adapter
// converters. The UI sends input_paths; input_path stays valid for API clients.
func (s *Server) normalizeInputs(single string, many []string) (string, []string, error) {
	paths := []string{}
	for _, path := range many {
		if strings.TrimSpace(path) != "" {
			paths = append(paths, cleanPath(path, s.modelsDir))
		}
	}
	if len(paths) > 0 {
		return "", paths, nil
	}
	if single == "" {
		return "", nil, fmt.Errorf("input_path or input_paths is required")
	}
	return cleanPath(single, s.modelsDir), nil, nil
}

type LoraNormalizeRequest struct {
	InputPath        string   `json:"input_path,omitempty"`
	InputPaths       []string `json:"input_paths,omitempty"`
	OutputPath       string   `json:"output_path"`
	OutputDir        string   `json:"output_dir"`
	OutputName       string   `json:"output_name"`
	Architecture     string   `json:"architecture"`
	DiffToLoraEnergy float64  `json:"diff_to_lora_energy"`
	LoKrToLoraEnergy float64  `json:"lokr_to_lora_energy"`
	DryRun           bool     `json:"dry_run"`
}

func (s *Server) handleLoraNormalize(w http.ResponseWriter, r *http.Request) {
	var req LoraNormalizeRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	input, inputs, err := s.normalizeInputs(req.InputPath, req.InputPaths)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	req.InputPath, req.InputPaths = input, inputs
	if req.DiffToLoraEnergy < 0 || req.DiffToLoraEnergy > 1 || req.LoKrToLoraEnergy < 0 || req.LoKrToLoraEnergy > 1 {
		writeError(w, http.StatusBadRequest, "*_energy must be in [0,1] (0 = keep as-is)")
		return
	}
	first := input
	if len(inputs) > 0 {
		first = inputs[0]
	}
	// Without an explicit folder every output lands next to its own input.
	stageDir := filepath.Dir(first)
	if req.OutputDir != "" {
		req.OutputDir = cleanPath(req.OutputDir, stageDir)
		stageDir = req.OutputDir
	}
	if req.OutputPath != "" {
		req.OutputPath = cleanPath(req.OutputPath, stageDir)
	}
	id := newID()
	ctx, cancel := context.WithCancel(context.Background())
	job := &Job{ID: id, CreatedAt: time.Now(), Events: make(chan Event, 512), cancel: cancel, Status: "starting lora-normalize"}
	s.jobs.Add(job)
	go func() {
		defer close(job.Events)
		payload, _ := json.Marshal(req)
		cmd := exec.CommandContext(ctx, s.python, filepath.Join(s.rootDir, "scripts", "go_bridge.py"), "lora-normalize", "--json", string(payload))
		cmd.Dir = s.rootDir
		cmd.Env = s.commandEnv()
		if err := s.runH3Command(ctx, cmd, job, stageDir, req.OutputPath); err != nil {
			status := "failed"
			if ctx.Err() != nil {
				status = "stopped"
			}
			job.setStatus(status)
			job.Emit(Event{Type: "error", Text: err.Error()})
			job.Emit(Event{Type: "done", Status: status})
			return
		}
		job.setStatus("finished")
	}()
	writeJSON(w, map[string]string{"job_id": id})
}

type MossLoraConvertRequest struct {
	InputPath    string   `json:"input_path,omitempty"`
	InputPaths   []string `json:"input_paths,omitempty"`
	KeepTextPart bool     `json:"keep_text_part"`
	OutputPath   string   `json:"output_path"`
	OutputDir    string   `json:"output_dir"`
	OutputName   string   `json:"output_name"`
	SvdEnergy    float64  `json:"svd_energy"`
	SvdMaxRank   int      `json:"svd_max_rank"`
	MergeDevice  string   `json:"merge_device"`
	CUDADevice   string   `json:"cuda_device"`
	DryRun       bool     `json:"dry_run"`
}

func (s *Server) handleMossLoraConvert(w http.ResponseWriter, r *http.Request) {
	var req MossLoraConvertRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	input, inputs, err := s.normalizeInputs(req.InputPath, req.InputPaths)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	req.InputPath, req.InputPaths = input, inputs
	if req.SvdEnergy < 0 || req.SvdEnergy > 1 || req.SvdMaxRank < 0 {
		writeError(w, http.StatusBadRequest, "svd_energy must be in [0,1] (0 = exact stacking) and svd_max_rank >= 0")
		return
	}
	first := input
	if len(inputs) > 0 {
		first = inputs[0]
	}
	// Without an explicit folder every output lands next to its own input.
	stageDir := filepath.Dir(first)
	if req.OutputDir != "" {
		req.OutputDir = cleanPath(req.OutputDir, stageDir)
		stageDir = req.OutputDir
	}
	if req.OutputPath != "" {
		req.OutputPath = cleanPath(req.OutputPath, stageDir)
	}
	id := newID()
	ctx, cancel := context.WithCancel(context.Background())
	job := &Job{ID: id, CreatedAt: time.Now(), Events: make(chan Event, 512), cancel: cancel, Status: "starting moss-lora-convert"}
	s.jobs.Add(job)
	go func() {
		defer close(job.Events)
		payload, _ := json.Marshal(req)
		cmd := exec.CommandContext(ctx, s.python, filepath.Join(s.rootDir, "scripts", "go_bridge.py"), "moss-lora-convert", "--json", string(payload))
		cmd.Dir = s.rootDir
		cmd.Env = s.commandEnv()
		if err := s.runH3Command(ctx, cmd, job, stageDir, req.OutputPath); err != nil {
			status := "failed"
			if ctx.Err() != nil {
				status = "stopped"
			}
			job.setStatus(status)
			job.Emit(Event{Type: "error", Text: err.Error()})
			job.Emit(Event{Type: "done", Status: status})
			return
		}
		job.setStatus("finished")
	}()
	writeJSON(w, map[string]string{"job_id": id})
}

func (s *Server) handleH3Prune(w http.ResponseWriter, r *http.Request) { s.handleH3(w, r, "h3-prune") }
func (s *Server) handleH3AdapterConvert(w http.ResponseWriter, r *http.Request) {
	s.handleH3(w, r, "h3-adapter-convert")
}
func (s *Server) handleH3DiffusersLora(w http.ResponseWriter, r *http.Request) {
	s.handleH3(w, r, "h3-diffusers-lora")
}
func (s *Server) handleH3(w http.ResponseWriter, r *http.Request, command string) {
	var req H3Request
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeError(w, 400, err.Error())
		return
	}
	if err := s.validateH3Request(&req, command); err != nil {
		writeError(w, 400, err.Error())
		return
	}
	id := newID()
	ctx, cancel := context.WithCancel(context.Background())
	job := &Job{ID: id, CreatedAt: time.Now(), Events: make(chan Event, 512), cancel: cancel, Status: "starting " + command}
	s.jobs.Add(job)
	go func() {
		defer close(job.Events)
		payload, _ := json.Marshal(req)
		cmd := exec.CommandContext(ctx, s.python, filepath.Join(s.rootDir, "scripts", "go_bridge.py"), command, "--json", string(payload))
		cmd.Dir = s.rootDir
		cmd.Env = s.commandEnv()
		stageDir := req.OutputDir
		if req.OutputPath != "" {
			stageDir = filepath.Dir(req.OutputPath)
		}
		if err := s.runH3Command(ctx, cmd, job, stageDir, req.OutputPath); err != nil {
			status := "failed"
			if ctx.Err() != nil {
				status = "stopped"
			}
			job.setStatus(status)
			job.Emit(Event{Type: "error", Text: err.Error()})
			job.Emit(Event{Type: "done", Status: status})
			return
		}
		job.setStatus("finished")
	}()
	writeJSON(w, map[string]string{"job_id": id})
}

type QuantizeRequest struct {
	H3QuantPolicy          string   `json:"h3_quant_policy"`
	VerboseLevel           string   `json:"verbose_level,omitempty"`
	PreserveLoaderMetadata *bool    `json:"preserve_loader_metadata,omitempty"`
	ModelsDir              string   `json:"models_dir"`
	OutputDir              string   `json:"output_dir"`
	SourcePath             string   `json:"source_path"`
	ModelName              string   `json:"model_name"`
	Formats                []string `json:"formats"`
	Architecture           string   `json:"architecture"`
	Strategy               string   `json:"strategy"`
	Optimizer              string   `json:"optimizer"`
	LowVRAM                bool     `json:"low_vram"`
	FullCheckpoint         bool     `json:"full_checkpoint"`
	Watermark              bool     `json:"watermark"`
}

type LoraSpec struct {
	Path     string  `json:"path"`
	Strength float64 `json:"strength"`
	Strategy string  `json:"strategy"`
}

type LoraMergeRequest struct {
	H3TurboComplete        bool       `json:"h3_turbo_complete"`
	MossTurboComplete      bool       `json:"moss_turbo_complete"`
	PreserveLoaderMetadata *bool      `json:"preserve_loader_metadata,omitempty"`
	BasePath               string     `json:"base_path"`
	ModelsDir              string     `json:"models_dir"`
	OutputDir              string     `json:"output_dir"`
	OutputPath             string     `json:"output_path"`
	OutputName             string     `json:"output_name"`
	Loras                  []LoraSpec `json:"loras"`
	Strategy               string     `json:"strategy"`
	Architecture           string     `json:"architecture"`
	GlobalStrength         float64    `json:"global_strength"`
	MergeAlgorithm         string     `json:"merge_algorithm"`
	ConsensusPreset        string     `json:"consensus_preset"`
	Adaptive               bool       `json:"adaptive"`
	DryRun                 bool       `json:"dry_run"`
	StrictMatching         bool       `json:"strict_matching"`
	AllowPartialUnmatched  bool       `json:"allow_partial_unmatched"`
	Krea2Unchain           bool       `json:"krea2_unchain"`
	ProtectTokenRefiner    bool       `json:"protect_token_refiner"`
	MergeDevice            string     `json:"merge_device"`
	CUDADevice             string     `json:"cuda_device"`
	VRAMHeadroomMB         int        `json:"vram_headroom_mb"`
	Watermark              bool       `json:"watermark"`
}

// Older clients may still send consensus_preset; only the former "balanced" exists.
const removedPresetMessage = "consensus_preset was removed except for \"balanced\", which is always used"

const removedGravitonMessage = "GRAVITON was removed from LoRA merging because it gave the same result as additive; use additive or comfyui"

type LoraComposeRequest struct {
	MergeAlgorithm  string     `json:"merge_algorithm"`
	ModelsDir       string     `json:"models_dir"`
	OutputPath      string     `json:"output_path"`
	OutputName      string     `json:"output_name"`
	Loras           []LoraSpec `json:"loras"`
	Architecture    string     `json:"architecture"`
	GlobalStrength  float64    `json:"global_strength"`
	OutputAdapter   string     `json:"output_adapter"`
	OutputRank      int        `json:"output_rank"`
	FrobeniusEnergy float64    `json:"frobenius_energy"`
	ConsensusPreset string     `json:"consensus_preset"`
	MismatchMode    string     `json:"mismatch_mode"`
	MergeDevice     string     `json:"merge_device"`
	CUDADevice      string     `json:"cuda_device"`
	VRAMHeadroomMB  int        `json:"vram_headroom_mb"`
	DryRun          bool       `json:"dry_run"`
}

type LoraExtractRequest struct {
	SelectedBlocks   []string `json:"selected_blocks,omitempty"`
	BasePath         string   `json:"base_path"`
	MergedPath       string   `json:"merged_path"`
	PrunedTargetPath string   `json:"pruned_target_path"`
	ModelsDir        string   `json:"models_dir"`
	OutputDir        string   `json:"output_dir"`
	OutputPath       string   `json:"output_path"`
	OutputName       string   `json:"output_name"`
	Architecture     string   `json:"architecture"`
	Recipe           string   `json:"recipe"`
	OutputMode       string   `json:"output_mode"` // Legacy alias for h3_full/h3_pruned.
	FrobeniusEnergy  float64  `json:"frobenius_energy"`
	MinRank          int      `json:"min_rank"`
	MaxRank          int      `json:"max_rank"`
	DryRun           bool     `json:"dry_run"`
}

type ModelMergeRequest struct {
	PreserveLoaderMetadata *bool  `json:"preserve_loader_metadata,omitempty"`
	BasePath               string `json:"base_path"`
	OverlayPath            string `json:"overlay_path"`
	ModelsDir              string `json:"models_dir"`
	OutputDir              string `json:"output_dir"`
	OutputPath             string `json:"output_path"`
	OutputName             string `json:"output_name"`
	Architecture           string `json:"architecture"`
	Recipe                 string `json:"recipe"`
	// h3_delta recipe options (ignored by splice recipes):
	// Rank 0 = exact delta; Rank N = SVD rank cap on SVD-eligible matrices.
	// Strength scales the delta (0 → treated as 1.0).
	Rank int `json:"rank"`
	// h3_graviton: Rank -1 = Gavish-Donoho auto threshold. AllowQuantizedInputs
	// accepts QuantStation W6A8-packed inputs (dequantized in-engine, merged
	// output stays float). Ignored by other recipes.
	AllowQuantizedInputs bool `json:"allow_quantized_inputs,omitempty"`
	// Structural-key preserve for h3_delta/h3_graviton (default on). Pointer
	// so an explicit false survives re-marshal to Python (omitempty would
	// drop a plain bool false and silently restore the default).
	PreserveStructural *bool   `json:"preserve_structural,omitempty"`
	Strength           float64 `json:"strength"`
	// h3_hybrid recipe options (ignored by delta recipes):
	// Block range for adaln_proj overlay (0-indexed, inclusive).
	// FinalAdalnFromOverlay adds final_layer.adaln_proj to the overlay set.
	// BlendMode: only "binary" is accepted for H3; LARV modes are rejected because
	// they produced black-video regressions even with bounded interpolation.
	BlockRangeStart int `json:"block_range_start"`
	BlockRangeEnd   int `json:"block_range_end"`
	// OverlayBlocks overrides the contiguous range when provided. A pointer
	// preserves an explicit empty list so Python can reject it instead of
	// silently falling back to the range.
	OverlayBlocks         *[]int `json:"overlay_blocks,omitempty"`
	ModalityMode          string `json:"modality_mode"` // whole or experimental split
	AudioBlocks           string `json:"audio_blocks"`  // all, selected, base
	TextBlocks            string `json:"text_blocks"`   // all, selected, base
	AudioOutFromOverlay   bool   `json:"audio_out_from_overlay"`
	FinalAdalnFromOverlay bool   `json:"final_adaln_from_overlay"`
	BlendMode             string `json:"blend_mode"`
	DryRun                bool   `json:"dry_run"`
	Watermark             bool   `json:"watermark"`
}

func (s *Server) handleQuantize(w http.ResponseWriter, r *http.Request) {
	var req QuantizeRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	if req.ModelsDir == "" {
		req.ModelsDir = s.modelsDir
	}
	if req.ModelName == "" || req.SourcePath == "" || len(req.Formats) == 0 {
		writeError(w, http.StatusBadRequest, "source, display name, and at least one format are required")
		return
	}
	if req.H3QuantPolicy == "" {
		req.H3QuantPolicy = "preserve_structural"
	}
	if !containsString([]string{"preserve_structural", "upstream_int8_convrot"}, req.H3QuantPolicy) {
		writeError(w, 400, "invalid H3 quant policy")
		return
	}
	if req.VerboseLevel != "" && !containsString([]string{"DEBUG", "VERBOSE", "NORMAL", "MINIMAL"}, req.VerboseLevel) {
		writeError(w, 400, "invalid verbose_level")
		return
	}
	if req.H3QuantPolicy == "upstream_int8_convrot" && (req.Architecture != "MiniMax H3" || req.Strategy != "Simple" || len(req.Formats) != 1 || req.Formats[0] != "INT8 Row-wise ConvRot Runtime") {
		writeError(w, 400, "upstream policy requires MiniMax H3, Simple and only INT8 ConvRot")
		return
	}
	for _, format := range req.Formats {
		if !quantCapabilityAllows(format, req.Architecture, req.Strategy) {
			writeError(w, http.StatusBadRequest,
				fmt.Sprintf("%s is not available for %s with %s strategy", format, req.Architecture, req.Strategy))
			return
		}
	}
	if containsString(req.Formats, "W6A8") && (filepath.Base(req.ModelName) != req.ModelName || strings.ContainsAny(req.ModelName, `/\`) || req.ModelName == "." || req.ModelName == "..") {
		writeError(w, http.StatusBadRequest, "W6A8 model name must be a filename without path separators")
		return
	}
	req.SourcePath = cleanPath(req.SourcePath, s.modelsDir)
	req.ModelsDir = cleanPath(req.ModelsDir, s.modelsDir)
	if req.OutputDir == "" {
		req.OutputDir = filepath.Dir(req.SourcePath)
	}
	req.OutputDir = cleanPath(req.OutputDir, filepath.Dir(req.SourcePath))
	id := newID()
	ctx, cancel := context.WithCancel(context.Background())
	job := &Job{
		ID:        id,
		CreatedAt: time.Now(),
		Events:    make(chan Event, 512),
		cancel:    cancel,
		Status:    "starting",
	}
	s.jobs.Add(job)
	go s.runQuantizeJob(ctx, job, req)
	writeJSON(w, map[string]string{"job_id": id})
}

func (s *Server) handleModelMerge(w http.ResponseWriter, r *http.Request) {
	var req ModelMergeRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	if req.ModelsDir == "" {
		req.ModelsDir = s.modelsDir
	}
	req.BasePath = cleanPath(req.BasePath, s.modelsDir)
	req.OverlayPath = cleanPath(req.OverlayPath, s.modelsDir)
	req.ModelsDir = cleanPath(req.ModelsDir, s.modelsDir)
	if req.OutputDir == "" {
		req.OutputDir = filepath.Dir(req.BasePath)
	}
	req.OutputDir = cleanPath(req.OutputDir, filepath.Dir(req.BasePath))
	if req.OutputPath != "" {
		req.OutputPath = cleanPath(req.OutputPath, req.OutputDir)
	}
	if req.Architecture == "" {
		req.Architecture = "MiniMax H3"
	}
	if req.Recipe == "" {
		req.Recipe = "h3_hybrid"
	}
	if req.Recipe == "ltx_blend" {
		if req.Architecture == "MiniMax H3" {
			req.Architecture = "LTX-2.3 / LTX-2.5"
		}
		if !containsString([]string{"LTX-2.3", "LTX-2.5", "LTX-2.3 / LTX-2.5"}, req.Architecture) {
			writeError(w, http.StatusBadRequest, "ltx_blend requires LTX-2.3 or LTX-2.5 as architecture")
			return
		}
	}
	if req.Recipe == "h3_hybrid" {
		if req.ModalityMode == "" {
			req.ModalityMode = "whole"
		}
		if req.AudioBlocks == "" {
			req.AudioBlocks = "all"
		}
		if req.TextBlocks == "" {
			req.TextBlocks = "all"
		}
		if req.ModalityMode != "whole" && req.ModalityMode != "split" {
			writeError(w, http.StatusBadRequest, "modality_mode must be whole or split")
			return
		}
		for _, mode := range []string{req.AudioBlocks, req.TextBlocks} {
			if mode != "" && mode != "all" && mode != "selected" && mode != "base" {
				writeError(w, http.StatusBadRequest, "audio_blocks and text_blocks must be all, selected or base")
				return
			}
		}
		if req.ModalityMode != "split" && (req.AudioOutFromOverlay ||
			(req.AudioBlocks != "" && req.AudioBlocks != "all") ||
			(req.TextBlocks != "" && req.TextBlocks != "all")) {
			writeError(w, http.StatusBadRequest, "audio/text bank options require modality split mode")
			return
		}
	}
	if req.Recipe == "h3_hybrid" && req.OverlayBlocks != nil {
		blocks := *req.OverlayBlocks
		if len(blocks) == 0 || len(blocks) > 50 {
			writeError(w, http.StatusBadRequest, "overlay_blocks must contain 1–50 block indices")
			return
		}
		seen := make(map[int]bool, len(blocks))
		for _, block := range blocks {
			if block < 0 || block > 49 || seen[block] {
				writeError(w, http.StatusBadRequest, "overlay_blocks must contain unique indices from 0 to 49")
				return
			}
			seen[block] = true
		}
	}
	id := newID()
	ctx, cancel := context.WithCancel(context.Background())
	job := &Job{
		ID:        id,
		CreatedAt: time.Now(),
		Events:    make(chan Event, 512),
		cancel:    cancel,
		Status:    "starting model merge",
	}
	s.jobs.Add(job)
	go s.runModelMergeJob(ctx, job, req)
	writeJSON(w, map[string]string{"job_id": id})
}

// resolveAdapterOutput matches TensorSpool's exact artifact and recipePath
// destinations before launch, so cancellation can unlink only owned publications.
func resolveAdapterOutput(outputPath, outputName, outputDir, defaultName string, inputs ...string) (string, error) {
	if outputName != "" && (filepath.Base(outputName) != outputName || strings.ContainsAny(outputName, "/\\") || outputName == "." || outputName == "..") {
		return "", fmt.Errorf("output_name must be a filename, not a path")
	}
	if outputPath == "" {
		if outputName == "" {
			outputName = defaultName
		}
		outputPath = filepath.Join(outputDir, outputName)
	}
	outputPath = expandBrowsePath(outputPath, outputDir)
	if !strings.HasSuffix(strings.ToLower(outputPath), ".safetensors") {
		outputPath += ".safetensors"
	}
	for _, target := range []string{outputPath, recipePath(outputPath)} {
		if _, err := os.Lstat(target); !os.IsNotExist(err) {
			return "", fmt.Errorf("output or recipe already exists or cannot be accessed: %s", target)
		}
	}
	parent, err := filepath.EvalSymlinks(filepath.Dir(outputPath))
	if err != nil {
		return "", fmt.Errorf("output parent must exist: %w", err)
	}
	outputPath = filepath.Join(parent, filepath.Base(outputPath))
	for _, input := range inputs {
		if input != "" && cleanPath(input, "") == outputPath {
			return "", fmt.Errorf("output aliases an input")
		}
	}
	return outputPath, nil
}

func (s *Server) handleLoraMerge(w http.ResponseWriter, r *http.Request) {
	var req LoraMergeRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	if req.BasePath == "" || len(req.Loras) == 0 {
		writeError(w, http.StatusBadRequest, "base checkpoint and at least one LoRA are required")
		return
	}
	if req.ModelsDir == "" {
		req.ModelsDir = s.modelsDir
	}
	req.BasePath = cleanPath(req.BasePath, s.modelsDir)
	req.ModelsDir = cleanPath(req.ModelsDir, s.modelsDir)
	if req.OutputDir == "" {
		req.OutputDir = filepath.Dir(req.BasePath)
	}
	req.OutputDir = cleanPath(req.OutputDir, filepath.Dir(req.BasePath))
	if req.OutputPath != "" {
		req.OutputPath = cleanPath(req.OutputPath, req.OutputDir)
	}
	if req.Strategy == "" {
		if req.Architecture == "" || req.Architecture == "LTX-2.3" || req.Architecture == "LTX-2.5" {
			req.Strategy = "All"
		} else {
			req.Strategy = "Balanced"
		}
	}
	if req.MergeAlgorithm == "" {
		req.MergeAlgorithm = "additive"
	}
	if req.MergeAlgorithm == "graviton" {
		writeError(w, http.StatusBadRequest, removedGravitonMessage)
		return
	}
	if !containsString([]string{"comfyui", "additive", "consensus"}, req.MergeAlgorithm) {
		writeError(w, http.StatusBadRequest, "merge_algorithm must be comfyui, additive, or consensus")
		return
	}
	if req.MergeAlgorithm == "comfyui" && req.Adaptive {
		writeError(w, http.StatusBadRequest, "ComfyUI mode cannot use adaptive scaling")
		return
	}
	if req.MossTurboComplete && req.Architecture != "MOSS Image" {
		writeError(w, 400, "MOSS Turbo complete requires the MOSS Image architecture")
		return
	}
	if req.H3TurboComplete && (req.Architecture != "MiniMax H3" || req.MergeAlgorithm != "additive" || req.Adaptive) {
		writeError(w, 400, "complete Turbo requires MiniMax H3 additive baking without adaptive scaling")
		return
	}
	if req.MergeAlgorithm == "consensus" && req.ConsensusPreset != "" && req.ConsensusPreset != "balanced" {
		writeError(w, http.StatusBadRequest, removedPresetMessage)
		return
	}
	if req.MergeAlgorithm == "consensus" && len(req.Loras) < 2 {
		writeError(w, http.StatusBadRequest, "consensus merge requires at least two LoRAs")
		return
	}
	if req.MergeAlgorithm == "consensus" && (req.Adaptive || req.Krea2Unchain) {
		writeError(w, http.StatusBadRequest, "consensus merge cannot use adaptive scaling or Krea 2 unchain")
		return
	}
	if req.MergeDevice == "" {
		req.MergeDevice = "auto"
	}
	if req.MergeDevice != "cpu" && req.MergeDevice != "auto" && req.MergeDevice != "cuda" {
		writeError(w, http.StatusBadRequest, "merge_device must be cpu, auto, or cuda")
		return
	}
	if req.CUDADevice == "" {
		req.CUDADevice = "cuda:0"
	}
	if req.VRAMHeadroomMB <= 0 {
		req.VRAMHeadroomMB = 1024
	}
	inputs := []string{req.BasePath}
	for i := range req.Loras {
		req.Loras[i].Path = cleanPath(req.Loras[i].Path, s.modelsDir)
		inputs = append(inputs, req.Loras[i].Path)
	}
	output, err := resolveAdapterOutput(req.OutputPath, req.OutputName, req.OutputDir, derivedName(req.BasePath, "merged"), inputs...)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	req.OutputPath = output
	id := newID()
	ctx, cancel := context.WithCancel(context.Background())
	job := &Job{
		ID:        id,
		CreatedAt: time.Now(),
		Events:    make(chan Event, 512),
		cancel:    cancel,
		Status:    "starting lora merge",
	}
	s.jobs.Add(job)
	go s.runLoraMergeJob(ctx, job, req)
	writeJSON(w, map[string]string{"job_id": id})
}

func (s *Server) handleLoraCompose(w http.ResponseWriter, r *http.Request) {
	var req LoraComposeRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	if req.MergeAlgorithm == "" {
		req.MergeAlgorithm = "consensus"
	}
	if req.MergeDevice != "" && !containsString([]string{"auto", "cpu", "cuda"}, req.MergeDevice) {
		writeError(w, 400, "merge_device must be auto, cpu or cuda")
		return
	}
	if req.MergeAlgorithm == "consensus" && req.ConsensusPreset != "" && req.ConsensusPreset != "balanced" {
		writeError(w, 400, removedPresetMessage)
		return
	}
	if req.CUDADevice != "" && req.CUDADevice != "cuda" {
		n, err := strconv.Atoi(strings.TrimPrefix(req.CUDADevice, "cuda:"))
		if !strings.HasPrefix(req.CUDADevice, "cuda:") || err != nil || n < 0 {
			writeError(w, 400, "invalid CUDA device")
			return
		}
	}
	if req.MergeAlgorithm == "graviton" {
		writeError(w, 400, removedGravitonMessage)
		return
	}
	if !containsString([]string{"comfyui", "consensus", "additive"}, req.MergeAlgorithm) {
		writeError(w, 400, "merge_algorithm must be comfyui, consensus, or additive")
		return
	}
	if len(req.Loras) < 2 {
		writeError(w, http.StatusBadRequest, "at least two adapters are required")
		return
	}
	if req.OutputAdapter == "" {
		req.OutputAdapter = "auto"
	}
	if req.OutputAdapter != "auto" && req.OutputAdapter != "lora" && req.OutputAdapter != "lokr" {
		writeError(w, http.StatusBadRequest, "output_adapter must be auto, lora, or lokr")
		return
	}
	if req.FrobeniusEnergy == 0 {
		req.FrobeniusEnergy = 0.99
	}
	if req.FrobeniusEnergy <= 0 || req.FrobeniusEnergy > 1 || req.OutputRank < 0 {
		writeError(w, http.StatusBadRequest, "frobenius_energy must be (0, 1] and output_rank non-negative")
		return
	}
	if req.MismatchMode == "" {
		req.MismatchMode = "error"
	}
	if req.MismatchMode != "error" && req.MismatchMode != "skip" {
		writeError(w, http.StatusBadRequest, "mismatch_mode must be error or skip")
		return
	}
	if req.ModelsDir == "" {
		req.ModelsDir = s.modelsDir
	}
	req.ModelsDir = cleanPath(req.ModelsDir, s.modelsDir)
	for i := range req.Loras {
		req.Loras[i].Path = cleanPath(req.Loras[i].Path, s.modelsDir)
	}
	if req.OutputPath == "" && req.OutputName != "" {
		req.OutputPath = filepath.Join(req.ModelsDir, req.OutputName+".safetensors")
	}
	if req.OutputPath == "" && !req.DryRun {
		writeError(w, http.StatusBadRequest, "output_path or output_name is required")
		return
	}
	if req.OutputPath != "" {
		req.OutputPath = cleanPath(req.OutputPath, req.ModelsDir)
	}
	if req.MergeDevice == "" {
		req.MergeDevice = "auto"
	}
	if req.CUDADevice == "" {
		req.CUDADevice = "cuda:0"
	}
	if req.VRAMHeadroomMB <= 0 {
		req.VRAMHeadroomMB = 1024
	}
	id := newID()
	ctx, cancel := context.WithCancel(context.Background())
	job := &Job{ID: id, CreatedAt: time.Now(), Events: make(chan Event, 512), cancel: cancel, Status: "starting lora composition"}
	s.jobs.Add(job)
	go s.runLoraComposeJob(ctx, job, req)
	writeJSON(w, map[string]string{"job_id": id})
}

func (s *Server) handleLoraExtract(w http.ResponseWriter, r *http.Request) {
	var req LoraExtractRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	if req.BasePath == "" || req.MergedPath == "" {
		writeError(w, http.StatusBadRequest, "base checkpoint and modified checkpoint are required")
		return
	}
	if req.SelectedBlocks != nil {
		if len(req.SelectedBlocks) == 0 {
			writeError(w, http.StatusBadRequest, "selected_blocks cannot be empty")
			return
		}
		seen := make(map[string]bool)
		for _, block := range req.SelectedBlocks {
			if block == "" || seen[block] {
				writeError(w, http.StatusBadRequest, "selected_blocks must contain unique non-empty block names")
				return
			}
			seen[block] = true
		}
	}
	if req.Recipe == "" {
		if req.OutputMode == "full" {
			req.Recipe = "h3_full"
		} else {
			req.Recipe = "h3_pruned"
		}
	}
	if req.Recipe != "generic" && req.Recipe != "h3_full" && req.Recipe != "h3_pruned" {
		writeError(w, http.StatusBadRequest, "recipe must be generic, h3_full, or h3_pruned")
		return
	}
	if req.Recipe != "generic" && req.Architecture != "MiniMax H3" {
		writeError(w, http.StatusBadRequest, "MiniMax H3 extraction recipes require the MiniMax H3 architecture")
		return
	}
	if req.Recipe == "h3_pruned" {
		req.OutputMode = "pruned"
	} else {
		req.OutputMode = "full"
	}
	if req.Recipe == "h3_pruned" && req.PrunedTargetPath == "" {
		writeError(w, http.StatusBadRequest, "a target pruned MiniMax H3 checkpoint is required for pruned extraction")
		return
	}
	if req.ModelsDir == "" {
		req.ModelsDir = s.modelsDir
	}
	req.BasePath = cleanPath(req.BasePath, s.modelsDir)
	req.MergedPath = cleanPath(req.MergedPath, s.modelsDir)
	if req.Recipe == "h3_pruned" {
		req.PrunedTargetPath = cleanPath(req.PrunedTargetPath, s.modelsDir)
	} else {
		req.PrunedTargetPath = ""
	}
	req.ModelsDir = cleanPath(req.ModelsDir, s.modelsDir)
	if req.OutputDir == "" {
		req.OutputDir = filepath.Dir(req.MergedPath)
	}
	req.OutputDir = cleanPath(req.OutputDir, filepath.Dir(req.MergedPath))
	defaultName := derivedName(req.MergedPath, "extract")
	output, err := resolveAdapterOutput(req.OutputPath, req.OutputName, req.OutputDir, defaultName, req.BasePath, req.MergedPath, req.PrunedTargetPath)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	req.OutputPath = output
	if req.FrobeniusEnergy == 0 {
		req.FrobeniusEnergy = 0.99
	}
	if req.MinRank == 0 {
		req.MinRank = 1
	}
	if req.FrobeniusEnergy <= 0 || req.FrobeniusEnergy > 1 || req.MinRank < 1 || req.MaxRank < 0 {
		writeError(w, http.StatusBadRequest, "frobenius_energy must be (0, 1], min_rank must be positive, and max_rank must be non-negative")
		return
	}
	id := newID()
	ctx, cancel := context.WithCancel(context.Background())
	job := &Job{ID: id, CreatedAt: time.Now(), Events: make(chan Event, 512), cancel: cancel, Status: "starting lora extract"}
	s.jobs.Add(job)
	go s.runLoraExtractJob(ctx, job, req)
	writeJSON(w, map[string]string{"job_id": id})
}

func (s *Server) handleExtractBlocks(w http.ResponseWriter, r *http.Request) {
	path := r.URL.Query().Get("path")
	if path == "" {
		writeError(w, http.StatusBadRequest, "base checkpoint path is required")
		return
	}
	out, err := s.runBridge(r.Context(), "extract-blocks", cleanPath(path, s.modelsDir))
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	w.Header().Set("Content-Type", "application/json")
	_, _ = w.Write(out)
}

func (s *Server) handleUpdate(w http.ResponseWriter, r *http.Request) {
	id := newID()
	ctx, cancel := context.WithCancel(context.Background())
	job := &Job{
		ID:        id,
		CreatedAt: time.Now(),
		Events:    make(chan Event, 512),
		cancel:    cancel,
		Status:    "starting update",
	}
	s.jobs.Add(job)
	go s.runUpdateJob(ctx, job)
	writeJSON(w, map[string]string{"job_id": id})
}

func (s *Server) handleMemoryClean(w http.ResponseWriter, r *http.Request) {
	before := readSystemStatus()

	runtime.GC()
	debug.FreeOSMemory()

	out, err := s.runBridge(r.Context(), "clean-memory")
	if err != nil {
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}

	runtime.GC()
	debug.FreeOSMemory()

	var bridge struct {
		Text string `json:"text"`
	}
	_ = json.Unmarshal(out, &bridge)

	after := readSystemStatus()
	text := formatMemoryCleanReport(before, after, bridge.Text)
	writeJSON(w, map[string]any{
		"text":   text,
		"before": before,
		"after":  after,
	})
}

func (s *Server) runQuantizeJob(ctx context.Context, job *Job, req QuantizeRequest) {
	defer close(job.Events)
	payload, _ := json.Marshal(req)
	cmd := exec.CommandContext(ctx, s.python, filepath.Join(s.rootDir, "scripts", "go_bridge.py"), "quantize", "--json", string(payload))
	cmd.Dir = s.rootDir
	cmd.Env = s.commandEnv()
	if containsString(req.Formats, "W6A8") {
		output := filepath.Join(req.OutputDir, quantStem(req.ModelName, "w6a8")+".safetensors")
		job.setStatus("running")
		err := os.MkdirAll(req.OutputDir, 0755)
		if err == nil {
			err = s.runH3Command(ctx, cmd, job, req.OutputDir, output)
		}
		status := "finished"
		if errors.Is(ctx.Err(), context.Canceled) {
			status = "stopped"
		} else if err != nil {
			status = "failed"
			job.Emit(Event{Type: "error", Text: err.Error()})
		}
		job.setStatus(status)
		job.Emit(Event{Type: "done", Status: status})
		return
	}
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		job.Emit(Event{Type: "error", Text: err.Error()})
		return
	}
	cmd.Stderr = cmd.Stdout
	if err := cmd.Start(); err != nil {
		job.Emit(Event{Type: "error", Text: err.Error()})
		return
	}
	job.setStatus("running")
	job.Emit(Event{Type: "status", Status: "running"})
	scanner := bufio.NewScanner(stdout)
	scanner.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)
	for scanner.Scan() {
		line := scanner.Bytes()
		var ev Event
		if err := json.Unmarshal(line, &ev); err == nil && ev.Type != "" {
			job.Emit(ev)
			if ev.Status != "" {
				job.setStatus(ev.Status)
			}
			continue
		}
		job.Emit(Event{Type: "log", Text: string(line) + "\n"})
	}
	if err := scanner.Err(); err != nil && !errors.Is(ctx.Err(), context.Canceled) {
		job.Emit(Event{Type: "error", Text: err.Error()})
	}
	err = cmd.Wait()
	if errors.Is(ctx.Err(), context.Canceled) {
		job.setStatus("stopped")
		job.Emit(Event{Type: "done", Status: "stopped"})
		return
	}
	if err != nil {
		job.setStatus("failed")
		job.Emit(Event{Type: "error", Text: err.Error()})
		job.Emit(Event{Type: "done", Status: "failed"})
		return
	}
	job.setStatus("finished")
	job.Emit(Event{Type: "done", Status: "finished"})
}

func (s *Server) runModelMergeJob(ctx context.Context, job *Job, req ModelMergeRequest) {
	defer close(job.Events)
	payload, _ := json.Marshal(req)
	cmd := exec.CommandContext(ctx, s.python, filepath.Join(s.rootDir, "scripts", "go_bridge.py"), "model-merge", "--json", string(payload))
	cmd.Dir = s.rootDir
	cmd.Env = s.commandEnv()
	if err := streamCommand(ctx, cmd, job); err != nil {
		if errors.Is(ctx.Err(), context.Canceled) {
			job.setStatus("model merge stopped")
			job.Emit(Event{Type: "done", Status: "model merge stopped"})
			return
		}
		job.setStatus("model merge failed")
		job.Emit(Event{Type: "error", Text: err.Error()})
		job.Emit(Event{Type: "done", Status: "model merge failed"})
		return
	}
	job.setStatus("model merge finished")
}

func (s *Server) runLoraComposeJob(ctx context.Context, job *Job, req LoraComposeRequest) {
	defer close(job.Events)
	payload, _ := json.Marshal(req)
	cmd := exec.CommandContext(ctx, s.python, filepath.Join(s.rootDir, "scripts", "go_bridge.py"), "lora-compose", "--json", string(payload))
	cmd.Dir = s.rootDir
	cmd.Env = s.commandEnv()
	stageDir := req.ModelsDir
	if req.OutputPath != "" {
		stageDir = filepath.Dir(req.OutputPath)
	}
	if err := s.runH3Command(ctx, cmd, job, stageDir, req.OutputPath); err != nil {
		if errors.Is(ctx.Err(), context.Canceled) {
			job.setStatus("lora composition stopped")
			job.Emit(Event{Type: "done", Status: "lora composition stopped"})
			return
		}
		job.setStatus("lora composition failed")
		job.Emit(Event{Type: "error", Text: err.Error()})
		job.Emit(Event{Type: "done", Status: "lora composition failed"})
		return
	}
	job.setStatus("lora composition finished")
}

func (s *Server) runLoraMergeJob(ctx context.Context, job *Job, req LoraMergeRequest) {
	defer close(job.Events)
	payload, _ := json.Marshal(req)
	cmd := exec.CommandContext(ctx, s.python, filepath.Join(s.rootDir, "scripts", "go_bridge.py"), "lora-merge", "--json", string(payload))
	cmd.Dir = s.rootDir
	cmd.Env = s.commandEnv()
	if err := s.runH3Command(ctx, cmd, job, filepath.Dir(req.OutputPath), req.OutputPath); err != nil {
		if errors.Is(ctx.Err(), context.Canceled) {
			job.setStatus("lora merge stopped")
			job.Emit(Event{Type: "done", Status: "lora merge stopped"})
			return
		}
		job.setStatus("lora merge failed")
		job.Emit(Event{Type: "error", Text: err.Error()})
		job.Emit(Event{Type: "done", Status: "lora merge failed"})
		return
	}
	job.setStatus("lora merge finished")
}

type updateStep struct {
	name string
	cmd  *exec.Cmd
}

func updateSteps(ctx context.Context, rootDir string) []updateStep {
	steps := []updateStep{
		{
			name: "source update",
			cmd:  exec.CommandContext(ctx, "git", "pull", "--ff-only"),
		},
		{
			name: "setup",
			cmd:  exec.CommandContext(ctx, "bash", filepath.Join(rootDir, "start-linux.sh"), "--setup-only"),
		},
		{
			name: "build",
			cmd:  exec.CommandContext(ctx, "go", "build", "-o", filepath.Join(rootDir, "quantstation.next"), "./cmd/quantstation"),
		},
	}
	for i := range steps {
		steps[i].cmd.Dir = rootDir
	}
	return steps
}

func (s *Server) runLoraExtractJob(ctx context.Context, job *Job, req LoraExtractRequest) {
	defer close(job.Events)
	payload, _ := json.Marshal(req)
	cmd := exec.CommandContext(ctx, s.python, filepath.Join(s.rootDir, "scripts", "go_bridge.py"), "lora-extract", "--json", string(payload))
	cmd.Dir = s.rootDir
	cmd.Env = s.commandEnv()
	stageDir := req.ModelsDir
	if req.OutputPath != "" {
		stageDir = filepath.Dir(req.OutputPath)
	}
	if err := s.runH3Command(ctx, cmd, job, stageDir, req.OutputPath); err != nil {
		if errors.Is(ctx.Err(), context.Canceled) {
			job.setStatus("lora extract stopped")
			job.Emit(Event{Type: "done", Status: "lora extract stopped"})
			return
		}
		job.setStatus("lora extract failed")
		job.Emit(Event{Type: "error", Text: err.Error()})
		job.Emit(Event{Type: "done", Status: "lora extract failed"})
		return
	}
	job.setStatus("lora extract finished")
}

func (s *Server) runUpdateJob(ctx context.Context, job *Job) {
	defer close(job.Events)
	job.setStatus("updating")
	job.Emit(Event{Type: "status", Status: "updating"})

	steps := updateSteps(ctx, s.rootDir)

	for _, step := range steps {
		job.Emit(Event{Type: "log", Text: fmt.Sprintf("\n-- %s --\n", step.name)})
		step.cmd.Dir = s.rootDir
		step.cmd.Env = s.commandEnv()
		if err := streamCommand(ctx, step.cmd, job); err != nil {
			if errors.Is(ctx.Err(), context.Canceled) {
				job.setStatus("update stopped")
				job.Emit(Event{Type: "done", Status: "update stopped"})
				return
			}
			job.setStatus("update failed")
			job.Emit(Event{Type: "error", Text: err.Error()})
			job.Emit(Event{Type: "done", Status: "update failed"})
			return
		}
		if step.name == "build" {
			nextPath := filepath.Join(s.rootDir, "quantstation.next")
			finalPath := filepath.Join(s.rootDir, "quantstation")
			if err := os.Rename(nextPath, finalPath); err != nil {
				job.setStatus("update failed")
				job.Emit(Event{Type: "error", Text: fmt.Sprintf("failed to replace binary: %v", err)})
				job.Emit(Event{Type: "done", Status: "update failed"})
				return
			}
		}
	}

	job.setStatus("restarting")
	job.Emit(Event{Type: "log", Text: "\nUpdate complete. Restarting Go app...\n"})
	job.Emit(Event{Type: "done", Status: "restarting"})

	go func() {
		time.Sleep(700 * time.Millisecond)
		if err := restartSelf(s.rootDir); err != nil {
			log.Printf("restart failed: %v", err)
			return
		}
		os.Exit(0)
	}()
}

func streamCommand(ctx context.Context, cmd *exec.Cmd, job *Job) error {
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return err
	}
	cmd.Stderr = cmd.Stdout
	if err := cmd.Start(); err != nil {
		return err
	}
	scanner := bufio.NewScanner(stdout)
	scanner.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)
	for scanner.Scan() {
		line := scanner.Bytes()
		var ev Event
		if err := json.Unmarshal(line, &ev); err == nil && ev.Type != "" {
			job.Emit(ev)
			if ev.Status != "" {
				job.setStatus(ev.Status)
			}
			continue
		}
		job.Emit(Event{Type: "log", Text: string(line) + "\n"})
	}
	if err := scanner.Err(); err != nil && !errors.Is(ctx.Err(), context.Canceled) {
		// A broken stream cannot be allowed to keep writing after the caller
		// cleans its owned staging root. Always reap the process before return.
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
		return err
	}
	return cmd.Wait()
}

func restartSelf(rootDir string) error {
	exe, err := os.Executable()
	if err != nil {
		return err
	}
	cmd := exec.Command(exe)
	cmd.Dir = rootDir
	cmd.Env = os.Environ()
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	return cmd.Start()
}

func (s *Server) handleJobEvents(w http.ResponseWriter, r *http.Request) {
	job := s.jobs.Get(r.PathValue("id"))
	if job == nil {
		writeError(w, http.StatusNotFound, "job not found")
		return
	}
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	flusher, ok := w.(http.Flusher)
	if !ok {
		writeError(w, http.StatusInternalServerError, "streaming unsupported")
		return
	}
	for {
		select {
		case ev, ok := <-job.Events:
			if !ok {
				return
			}
			data, _ := json.Marshal(ev)
			_, _ = fmt.Fprintf(w, "data: %s\n\n", data)
			flusher.Flush()
		case <-r.Context().Done():
			return
		}
	}
}

func (s *Server) handleJobLog(w http.ResponseWriter, r *http.Request) {
	job := s.jobs.Get(r.PathValue("id"))
	if job == nil {
		writeError(w, http.StatusNotFound, "job not found")
		return
	}
	writeJSON(w, map[string]any{"id": job.ID, "status": job.getStatus(), "events": job.events()})
}

func (s *Server) handleJobStop(w http.ResponseWriter, r *http.Request) {
	job := s.jobs.Get(r.PathValue("id"))
	if job == nil {
		writeError(w, http.StatusNotFound, "job not found")
		return
	}
	job.cancel()
	writeJSON(w, map[string]string{"status": "stopping"})
}

func (s *Server) handleJobSummary(w http.ResponseWriter, r *http.Request) {
	job := s.jobs.Get(r.PathValue("id"))
	if job == nil {
		writeError(w, http.StatusNotFound, "job not found")
		return
	}
	job.mu.Lock()
	status := job.Status
	job.mu.Unlock()

	if status == "" || status == "starting" {
		writeJSON(w, map[string]any{"id": job.ID, "status": "running"})
		return
	}
	// If the job is in a terminal state (finished/stopped/failed), mark it as no longer needed.
	switch status {
	case "finished", "stopped", "failed":
		writeJSON(w, map[string]any{"id": job.ID, "status": status})
	default:
		if strings.Contains(status, "merge") || strings.Contains(status, "update") {
			status = strings.ReplaceAll(strings.ToLower(status), " ", "_") + "-running"
		} else if !strings.Contains(status, "-running") && !strings.HasSuffix(status, "stopped") && status != "finished" && status != "failed" {
			if !strings.ContainsAny(status, "/\\ ") {
				status = status + "-running"
			}
		}
		writeJSON(w, map[string]any{"id": job.ID, "status": status})
	}
}

func (s *Server) handleScan(w http.ResponseWriter, r *http.Request) {
	var in struct {
		Path string `json:"path"`
	}
	_ = json.NewDecoder(r.Body).Decode(&in)
	out, err := s.runBridge(r.Context(), "scan", cleanPath(in.Path, s.modelsDir))
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	w.Header().Set("Content-Type", "application/json")
	_, _ = w.Write(out)
}

func (s *Server) handleAudit(w http.ResponseWriter, r *http.Request) {
	var in struct {
		Path         string `json:"path"`
		Architecture string `json:"architecture"`
	}
	_ = json.NewDecoder(r.Body).Decode(&in)
	out, err := s.runBridge(r.Context(), "audit", cleanPath(in.Path, s.modelsDir), "--architecture", in.Architecture)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	w.Header().Set("Content-Type", "application/json")
	_, _ = w.Write(out)
}

func (s *Server) handleWatermarkStatus(w http.ResponseWriter, r *http.Request) {
	out, err := s.runBridge(r.Context(), "watermark-status")
	if err != nil {
		writeJSON(w, map[string]any{"available": false, "cipher_ok": true, "note": "could not resolve watermark status"})
		return
	}
	w.Header().Set("Content-Type", "application/json")
	_, _ = w.Write(out)
}

func (s *Server) handleShutdown(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, map[string]string{"status": "shutting down"})
	go func() {
		time.Sleep(500 * time.Millisecond)
		s.http.Shutdown(context.Background())
		os.Exit(0)
	}()
}

func computeBinaryHash() string {
	exe, err := os.Executable()
	if err != nil {
		return "unknown"
	}
	data, err := os.ReadFile(exe)
	if err != nil {
		return "unknown"
	}
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])[:16]
}

func newID() string {
	var b [8]byte
	if _, err := io.ReadFull(rand.Reader, b[:]); err != nil {
		return strconv.FormatInt(time.Now().UnixNano(), 36)
	}
	return hex.EncodeToString(b[:])
}

type Event struct {
	Type   string         `json:"type"`
	Text   string         `json:"text,omitempty"`
	Status string         `json:"status,omitempty"`
	Data   map[string]any `json:"data,omitempty"`
}

type Job struct {
	ID        string
	CreatedAt time.Time
	Events    chan Event
	cancel    context.CancelFunc
	mu        sync.Mutex
	Status    string
	log       []Event // retained for the queue report (/api/jobs/{id}/log)
}

func (j *Job) Emit(ev Event) {
	j.mu.Lock()
	if len(j.log) < 4000 {
		j.log = append(j.log, ev)
	}
	j.mu.Unlock()
	select {
	case j.Events <- ev:
	default:
		log.Printf("job %s event buffer full, dropping event", j.ID)
	}
}

func (j *Job) getStatus() string {
	j.mu.Lock()
	defer j.mu.Unlock()
	return j.Status
}

func (j *Job) events() []Event {
	j.mu.Lock()
	defer j.mu.Unlock()
	return append([]Event(nil), j.log...)
}

func (j *Job) setStatus(status string) {
	j.mu.Lock()
	defer j.mu.Unlock()
	j.Status = status
}

type JobStore struct {
	mu   sync.Mutex
	jobs map[string]*Job
}

func NewJobStore() *JobStore {
	return &JobStore{jobs: map[string]*Job{}}
}

func (s *JobStore) Add(job *Job) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.jobs[job.ID] = job
}

func (s *JobStore) Get(id string) *Job {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.jobs[id]
}

type systemStatus struct {
	CPUPercent  float64 `json:"cpu_percent"`
	RAMUsedGB   float64 `json:"ram_used_gb"`
	RAMTotalGB  float64 `json:"ram_total_gb"`
	GPU         string  `json:"gpu"`
	VRAM        string  `json:"vram"`
	GPUPercent  float64 `json:"gpu_percent"`
	VRAMPercent float64 `json:"vram_percent"`
}

func (s *Server) handleSystem(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, readSystemStatus())
}

func readSystemStatus() systemStatus {
	status := systemStatus{GPU: "Idle", VRAM: "n/a"}
	if data, err := os.ReadFile("/proc/meminfo"); err == nil {
		total, available := parseMeminfo(string(data))
		if total > 0 {
			status.RAMTotalGB = float64(total) / 1024 / 1024
			status.RAMUsedGB = float64(total-available) / 1024 / 1024
		}
	}
	status.CPUPercent = readLoadPercent()
	if gpu, vram, gpuPct, vramPct := readNvidia(); gpu != "" {
		status.GPU = gpu
		status.VRAM = vram
		status.GPUPercent = gpuPct
		status.VRAMPercent = vramPct
	}
	return status
}

func formatMemoryCleanReport(before, after systemStatus, bridgeText string) string {
	var b strings.Builder
	b.WriteString("Memory cleanup complete.\n")
	if before.RAMTotalGB > 0 && after.RAMTotalGB > 0 {
		freed := before.RAMUsedGB - after.RAMUsedGB
		b.WriteString(fmt.Sprintf("RAM: %.1f/%.1fGB -> %.1f/%.1fGB", before.RAMUsedGB, before.RAMTotalGB, after.RAMUsedGB, after.RAMTotalGB))
		if freed > 0 {
			b.WriteString(fmt.Sprintf(" (%.1fGB lower)", freed))
		}
		b.WriteString("\n")
	}
	if before.VRAM != "n/a" || after.VRAM != "n/a" {
		b.WriteString(fmt.Sprintf("VRAM: %s -> %s\n", before.VRAM, after.VRAM))
	}
	if strings.TrimSpace(bridgeText) != "" {
		b.WriteString("\n")
		b.WriteString(strings.TrimSpace(bridgeText))
		b.WriteString("\n")
	}
	b.WriteString("\nSafe mode: this does not kill processes, reset GPUs, or drop kernel page cache.")
	return b.String()
}

func parseMeminfo(text string) (totalKB, availableKB int64) {
	for _, line := range strings.Split(text, "\n") {
		fields := strings.Fields(line)
		if len(fields) < 2 {
			continue
		}
		val, _ := strconv.ParseInt(fields[1], 10, 64)
		switch fields[0] {
		case "MemTotal:":
			totalKB = val
		case "MemAvailable:":
			availableKB = val
		}
	}
	return
}

func readLoadPercent() float64 {
	data, err := os.ReadFile("/proc/loadavg")
	if err != nil {
		return 0
	}
	fields := strings.Fields(string(data))
	if len(fields) == 0 {
		return 0
	}
	load, _ := strconv.ParseFloat(fields[0], 64)
	cpus := float64(1)
	if n, err := os.ReadFile("/proc/cpuinfo"); err == nil {
		cpus = float64(strings.Count(string(n), "processor\t:"))
		if cpus < 1 {
			cpus = 1
		}
	}
	return min(load/cpus*100, 100)
}

func readNvidia() (string, string, float64, float64) {
	cmd := exec.Command("nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits")
	cmd.SysProcAttr = &syscall.SysProcAttr{}
	out, err := cmd.Output()
	if err != nil {
		return "", "", 0, 0
	}
	lines := strings.Split(strings.TrimSpace(string(out)), "\n")
	var utils []string
	var used, total float64
	var utilSum float64
	var utilCount float64
	for i, line := range lines {
		parts := strings.Split(line, ",")
		if len(parts) != 3 {
			continue
		}
		util := strings.TrimSpace(parts[0])
		utils = append(utils, fmt.Sprintf("G%d %s%%", i, util))
		if uPct, err := strconv.ParseFloat(util, 64); err == nil {
			utilSum += uPct
			utilCount++
		}
		u, _ := strconv.ParseFloat(strings.TrimSpace(parts[1]), 64)
		t, _ := strconv.ParseFloat(strings.TrimSpace(parts[2]), 64)
		used += u / 1024
		total += t / 1024
	}
	if len(utils) == 0 {
		return "", "", 0, 0
	}
	gpuPct := 0.0
	if utilCount > 0 {
		gpuPct = utilSum / utilCount
	}
	vramPct := 0.0
	if total > 0 {
		vramPct = used / total * 100
	}
	return strings.Join(utils, " "), fmt.Sprintf("%.1f/%.1fGB", used, total), gpuPct, vramPct
}
