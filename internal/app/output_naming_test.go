package app

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

func TestOutputNamingMatchesPython(t *testing.T) {
	raw, err := os.ReadFile(filepath.Join("..", "..", "tests", "fixtures", "output_naming.json"))
	if err != nil {
		t.Fatal(err)
	}
	var cases struct {
		Quant, Derived [][3]string
		Recipe         [][2]string
	}
	if err := json.Unmarshal(raw, &cases); err != nil {
		t.Fatal(err)
	}
	if len(cases.Quant) == 0 || len(cases.Derived) == 0 || len(cases.Recipe) == 0 {
		t.Fatal("empty fixture")
	}
	for _, c := range cases.Quant {
		if got := quantStem(c[0], c[1]); got != c[2] {
			t.Errorf("quantStem(%q, %q) = %q, want %q", c[0], c[1], got, c[2])
		}
	}
	for _, c := range cases.Derived {
		if got := derivedName(c[0], c[1]); got != c[2] {
			t.Errorf("derivedName(%q, %q) = %q, want %q", c[0], c[1], got, c[2])
		}
	}
	for _, c := range cases.Recipe {
		if got := recipePath(c[0]); got != c[1] {
			t.Errorf("recipePath(%q) = %q, want %q", c[0], got, c[1])
		}
	}
}
