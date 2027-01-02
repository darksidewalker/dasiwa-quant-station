package app

import (
	"path/filepath"
	"regexp"
	"strings"
)

// Mirrors core/output_naming.py: the server must predict the exact paths Python
// publishes so cancellation can unlink them. Both sides are checked against
// tests/fixtures/output_naming.json.

var sourcePrecision = regexp.MustCompile(`(?i)[-_. ](?:bf16|fp16|fp32|f16|f32)$`)

func appendTag(name, tag string) string {
	sep := "-"
	base := filepath.Base(name)
	if strings.Count(base, "_") > strings.Count(base, "-") {
		sep = "_"
	}
	tag = strings.ReplaceAll(tag, "-", sep)
	if regexp.MustCompile(`(?i)[-_. ]` + regexp.QuoteMeta(tag) + `$`).MatchString(name) {
		return name
	}
	return name + sep + tag
}

func quantStem(name, tag string) string {
	return appendTag(sourcePrecision.ReplaceAllString(name, ""), tag)
}

func derivedName(source, tag string) string {
	base := filepath.Base(source)
	return appendTag(strings.TrimSuffix(base, filepath.Ext(base)), tag) + ".safetensors"
}

func recipePath(output string) string {
	stem := strings.TrimSuffix(output, filepath.Ext(output))
	if stem == "" || strings.HasSuffix(stem, string(filepath.Separator)) {
		stem = output // ".safetensors" is a dotfile without an extension
	}
	return stem + ".txt"
}
