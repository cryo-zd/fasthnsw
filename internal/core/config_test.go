package core

import (
	"math"
	"testing"
)

func TestDefaultConfig(t *testing.T) {
	cfg := DefaultConfig()
	if cfg.Metric != MetricL2 || cfg.M != defaultM || cfg.EfConstruction != defaultEfConstruction ||
		cfg.K0 != defaultK0 || cfg.CandidateK != defaultCandidateK || cfg.ConstructionL != defaultConstructionL ||
		cfg.Alpha != defaultAlpha || cfg.Iterations != defaultIterations || cfg.Seed != defaultSeed ||
		cfg.Workers <= 0 || cfg.CandidateRecall != defaultCandidateRecall || cfg.CandidateControls != defaultCandidateControls {
		t.Fatalf("DefaultConfig() = %+v, does not match package defaults", cfg)
	}
}

func TestNewConfigNormalization(t *testing.T) {
	idx, err := New(Config{})
	if err != nil {
		t.Fatalf("New(Config{}) returned error: %v", err)
	}
	if idx.cfg.M != defaultM || idx.cfg.Workers <= 0 || idx.cfg.CandidateK != idx.cfg.ConstructionL {
		t.Fatalf("normalized config = %+v, want defaults with CandidateK == ConstructionL", idx.cfg)
	}

	alias, err := New(Config{EfConstruction: 64})
	if err != nil {
		t.Fatalf("New with EfConstruction returned error: %v", err)
	}
	if alias.cfg.ConstructionL != 64 || alias.cfg.CandidateK != 64 {
		t.Fatalf("alias config = ConstructionL:%d CandidateK:%d, want both 64", alias.cfg.ConstructionL, alias.cfg.CandidateK)
	}

	separate, err := New(Config{CandidateK: 16, ConstructionL: 64})
	if err != nil {
		t.Fatalf("New with separate candidate settings returned error: %v", err)
	}
	if separate.cfg.CandidateK != 16 || separate.cfg.ConstructionL != 64 {
		t.Fatalf("separate config = CandidateK:%d ConstructionL:%d, want 16 and 64", separate.cfg.CandidateK, separate.cfg.ConstructionL)
	}
}

func TestNewRejectsInvalidConfig(t *testing.T) {
	tests := []struct {
		name string
		cfg  Config
	}{
		{name: "metric", cfg: Config{Metric: Metric(99)}},
		{name: "dim", cfg: Config{Dim: -1}},
		{name: "m", cfg: Config{M: -1}},
		{name: "construction l less than candidate k", cfg: Config{CandidateK: 16, ConstructionL: 8}},
		{name: "alpha", cfg: Config{Alpha: 59}},
		{name: "alpha high", cfg: Config{Alpha: 181}},
		{name: "alpha nan", cfg: Config{Alpha: math.NaN()}},
		{name: "candidate recall", cfg: Config{CandidateRecall: 1.01}},
		{name: "workers", cfg: Config{Workers: -1}},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if _, err := New(tt.cfg); err == nil {
				t.Fatal("New returned nil error")
			}
		})
	}
}
