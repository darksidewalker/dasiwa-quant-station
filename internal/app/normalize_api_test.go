package app

import (
	"path/filepath"
	"reflect"
	"testing"
)

func TestNormalizeInputs(t *testing.T) {
	dir := t.TempDir()
	s := &Server{modelsDir: dir}
	a, b := filepath.Join(dir, "a.safetensors"), filepath.Join(dir, "b.safetensors")

	single, many, err := s.normalizeInputs("", []string{a, " ", b})
	if err != nil || single != "" || !reflect.DeepEqual(many, []string{a, b}) {
		t.Fatalf("input_paths from the UI: %q %v %v", single, many, err)
	}
	if single, many, err = s.normalizeInputs(a, nil); err != nil || single != a || many != nil {
		t.Fatalf("legacy input_path: %q %v %v", single, many, err)
	}
	if _, _, err = s.normalizeInputs("", []string{""}); err == nil {
		t.Fatal("empty request must fail")
	}
}
