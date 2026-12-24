package core

import (
	"errors"
	"testing"

	"github.com/cryo-zd/fasthnsw/internal/eval"
	"github.com/cryo-zd/fasthnsw/internal/synth"
)

func TestBuildStoresVectorsAndConstructsGraph(t *testing.T) {
	idx, err := New(Config{Dim: 2})
	if err != nil {
		t.Fatalf("New returned error: %v", err)
	}

	err = idx.Build([][]float32{{1, 2}, {3, 4}})
	if err != nil {
		t.Fatalf("Build returned error: %v", err)
	}
	if idx.dim != 2 {
		t.Fatalf("idx.dim = %d, want 2", idx.dim)
	}
	if idx.count != 2 {
		t.Fatalf("idx.count = %d, want 2", idx.count)
	}
	if len(idx.vectors) != 4 {
		t.Fatalf("len(idx.vectors) = %d, want 4", len(idx.vectors))
	}
	if idx.vectors[0] != 1 || idx.vectors[3] != 4 {
		t.Fatalf("stored vectors = %v, want flattened input", idx.vectors)
	}
	if !idx.graphReady {
		t.Fatal("idx.graphReady = false, want true")
	}
	if idx.entryPoint < 0 {
		t.Fatalf("idx.entryPoint = %d, want non-negative", idx.entryPoint)
	}
	if len(idx.layers) == 0 {
		t.Fatal("idx.layers is empty")
	}
	if len(idx.levels) != idx.count {
		t.Fatalf("len(idx.levels) = %d, want %d", len(idx.levels), idx.count)
	}
}

func TestBuildInfersDimension(t *testing.T) {
	idx, err := New(Config{})
	if err != nil {
		t.Fatalf("New returned error: %v", err)
	}

	err = idx.Build([][]float32{{1, 2, 3}, {4, 5, 6}})
	if err != nil {
		t.Fatalf("Build returned error: %v", err)
	}
	if idx.dim != 3 {
		t.Fatalf("idx.dim = %d, want 3", idx.dim)
	}
	if idx.cfg.Dim != 3 {
		t.Fatalf("idx.cfg.Dim = %d, want 3", idx.cfg.Dim)
	}
}

func TestBuildStoresNormalizedCosineVectors(t *testing.T) {
	idx, err := New(Config{Metric: MetricCosine})
	if err != nil {
		t.Fatalf("New returned error: %v", err)
	}

	err = idx.Build([][]float32{{3, 4}})
	if err != nil {
		t.Fatalf("Build returned error: %v", err)
	}
	if !almostEqual(idx.vectors[0], 0.6) || !almostEqual(idx.vectors[1], 0.8) {
		t.Fatalf("stored cosine vector = %v, want normalized [0.6 0.8]", idx.vectors)
	}
}

func TestBuildRejectsInvalidVectors(t *testing.T) {
	idx, err := New(Config{Dim: 2})
	if err != nil {
		t.Fatalf("New returned error: %v", err)
	}

	tests := []struct {
		name    string
		vectors [][]float32
	}{
		{name: "empty", vectors: nil},
		{name: "zero dim", vectors: [][]float32{{}}},
		{name: "mismatch", vectors: [][]float32{{1, 2}, {3}}},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := idx.Build(tt.vectors)
			if err == nil {
				t.Fatal("Build returned nil error")
			}
		})
	}
}

func TestBuildRejectsCosineZeroVector(t *testing.T) {
	idx, err := New(Config{Metric: MetricCosine, Dim: 2})
	if err != nil {
		t.Fatalf("New returned error: %v", err)
	}

	err = idx.Build([][]float32{{1, 0}, {0, 0}})
	if err == nil {
		t.Fatal("Build returned nil error")
	}
}

func TestSearchValidatesInputsBeforeGraphCheck(t *testing.T) {
	idx, err := New(Config{Dim: 2})
	if err != nil {
		t.Fatalf("New returned error: %v", err)
	}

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
			_, err := idx.Search(tt.query, tt.k, tt.efSearch)
			if err == nil {
				t.Fatal("Search returned nil error")
			}
		})
	}
}

func TestSearchUnbuiltIndexReturnsNotBuilt(t *testing.T) {
	idx, err := New(Config{Dim: 2})
	if err != nil {
		t.Fatalf("New returned error: %v", err)
	}

	_, err = idx.Search([]float32{1, 2}, 1, 1)
	if !errors.Is(err, ErrIndexNotBuilt) {
		t.Fatalf("Search error = %v, want ErrIndexNotBuilt", err)
	}
}

func TestSearchTrustsReadyGraphInHotPath(t *testing.T) {
	idx, err := New(Config{Dim: 2})
	if err != nil {
		t.Fatalf("New returned error: %v", err)
	}
	err = idx.Build([][]float32{{0, 0}, {1, 0}})
	if err != nil {
		t.Fatalf("Build returned error: %v", err)
	}

	idx.layers = [][][]int{{{1}}}
	idx.entryPoint = 0
	idx.maxLayer = 0
	idx.graphReady = true

	got, err := idx.Search([]float32{0, 0}, 1, 1)
	if err != nil {
		t.Fatalf("Search returned error: %v", err)
	}
	assertResults(t, got, []Result{{ID: 0, Distance: 0}})
}

func TestBuildSearchRecallClusteredData(t *testing.T) {
	vectors := synth.ClusteredVectors(180, 6, 6)
	queries := synth.ClusteredQueries(36, 6, 6)
	idx := mustBuildIndex(t, recallTestConfig(6), vectors)

	recall := averageRecallAtK(t, idx, queries, 10, 48)
	if recall < 0.85 {
		t.Fatalf("clustered Recall@10 = %.3f, want >= 0.85", recall)
	}
}

func TestBuildSearchRecallUniformData(t *testing.T) {
	vectors := synth.UniformVectors(160, 5)
	queries := synth.UniformQueries(32, 5)
	idx := mustBuildIndex(t, recallTestConfig(5), vectors)

	recall := averageRecallAtK(t, idx, queries, 10, 64)
	if recall < 0.70 {
		t.Fatalf("uniform Recall@10 = %.3f, want >= 0.70", recall)
	}
}

func TestBuildSearchResultsDeterministicWithFixedSeed(t *testing.T) {
	vectors := synth.ClusteredVectors(120, 4, 4)
	queries := synth.ClusteredQueries(8, 4, 4)
	cfg := recallTestConfig(4)

	left := mustBuildIndex(t, cfg, vectors)
	right := mustBuildIndex(t, cfg, vectors)

	for _, query := range queries {
		leftResults, err := left.Search(query, 10, 48)
		if err != nil {
			t.Fatalf("left Search returned error: %v", err)
		}
		rightResults, err := right.Search(query, 10, 48)
		if err != nil {
			t.Fatalf("right Search returned error: %v", err)
		}
		assertResults(t, leftResults, rightResults)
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
