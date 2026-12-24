package core

import (
	"errors"
	"testing"

	"github.com/cryo-zd/fasthnsw/internal/eval"
	"github.com/cryo-zd/fasthnsw/internal/synth"
)

func TestBuildInfersDimension(t *testing.T) {
	idx, err := New(Config{})
	if err != nil {
		t.Fatalf("New returned error: %v", err)
	}
	if err := idx.Build([][]float32{{1, 2, 3}, {4, 5, 6}}); err != nil {
		t.Fatalf("Build returned error: %v", err)
	}

	got, err := idx.Search([]float32{1, 2, 3}, 1, 1)
	if err != nil {
		t.Fatalf("Search returned error: %v", err)
	}
	assertResults(t, got, []Result{{ID: 0, Distance: 0}})
}

func TestBuildRejectsInvalidVectors(t *testing.T) {
	tests := []struct {
		name    string
		cfg     Config
		vectors [][]float32
	}{
		{name: "empty", cfg: Config{Dim: 2}, vectors: nil},
		{name: "zero dim", cfg: Config{Dim: 2}, vectors: [][]float32{{}}},
		{name: "mismatch", cfg: Config{Dim: 2}, vectors: [][]float32{{1, 2}, {3}}},
		{name: "cosine zero", cfg: Config{Metric: MetricCosine, Dim: 2}, vectors: [][]float32{{1, 0}, {0, 0}}},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			idx, err := New(tt.cfg)
			if err != nil {
				t.Fatalf("New returned error: %v", err)
			}
			if err := idx.Build(tt.vectors); err == nil {
				t.Fatal("Build returned nil error")
			}
		})
	}
}

func TestSearchRejectsInvalidInput(t *testing.T) {
	idx := mustBuildIndex(t, Config{Dim: 2}, [][]float32{{0, 0}, {1, 0}})
	tests := []struct {
		name     string
		query    []float32
		k        int
		efSearch int
	}{
		{name: "empty query", query: nil, k: 1, efSearch: 2},
		{name: "wrong dimension", query: []float32{1}, k: 1, efSearch: 2},
		{name: "bad k", query: []float32{1, 2}, k: 0, efSearch: 2},
		{name: "bad efSearch", query: []float32{1, 2}, k: 1, efSearch: 0},
		{name: "efSearch less than k", query: []float32{1, 2}, k: 2, efSearch: 1},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if _, err := idx.Search(tt.query, tt.k, tt.efSearch); err == nil {
				t.Fatal("Search returned nil error")
			}
		})
	}

	cosine := mustBuildIndex(t, Config{Metric: MetricCosine, Dim: 2}, [][]float32{{1, 0}, {0, 1}})
	if _, err := cosine.Search([]float32{0, 0}, 1, 1); err == nil {
		t.Fatal("Search with cosine zero query returned nil error")
	}
}

func TestSearchUnbuiltIndexReturnsNotBuilt(t *testing.T) {
	idx, err := New(Config{Dim: 2})
	if err != nil {
		t.Fatalf("New returned error: %v", err)
	}
	if _, err := idx.Search([]float32{1, 2}, 1, 1); !errors.Is(err, ErrIndexNotBuilt) {
		t.Fatalf("Search error = %v, want ErrIndexNotBuilt", err)
	}
}

func TestBuildSearchRecall(t *testing.T) {
	tests := []struct {
		name    string
		vectors [][]float32
		queries [][]float32
		dim     int
		ef      int
		min     float64
	}{
		{
			name:    "clustered",
			vectors: synth.ClusteredVectors(180, 6, 6),
			queries: synth.ClusteredQueries(36, 6, 6),
			dim:     6,
			ef:      48,
			min:     0.85,
		},
		{
			name:    "uniform",
			vectors: synth.UniformVectors(160, 5),
			queries: synth.UniformQueries(32, 5),
			dim:     5,
			ef:      64,
			min:     0.70,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			idx := mustBuildIndex(t, recallTestConfig(tt.dim), tt.vectors)
			if recall := averageRecallAtK(t, idx, tt.queries, 10, tt.ef); recall < tt.min {
				t.Fatalf("Recall@10 = %.3f, want >= %.2f", recall, tt.min)
			}
		})
	}
}

func recallTestConfig(dim int) Config {
	return Config{
		Dim:               dim,
		M:                 12,
		K0:                32,
		CandidateK:        32,
		ConstructionL:     64,
		Alpha:             67,
		Iterations:        3,
		Seed:              41,
		CandidateRecall:   0.90,
		CandidateControls: 64,
	}
}

func averageRecallAtK(t *testing.T, idx *Index, queries [][]float32, k int, efSearch int) float64 {
	t.Helper()

	var total float64
	for _, query := range queries {
		got, err := idx.Search(query, k, efSearch)
		if err != nil {
			t.Fatalf("Search returned error: %v", err)
		}
		want, err := ExactTopK(idx.vectors, idx.dim, idx.cfg.Metric, query, k)
		if err != nil {
			t.Fatalf("ExactTopK returned error: %v", err)
		}
		total += eval.RecallAtK(ResultIDs(got, k), ResultIDs(want, k), k)
	}
	return total / float64(len(queries))
}
