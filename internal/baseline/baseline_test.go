package baseline

import (
	"bytes"
	"testing"

	"github.com/cryo-zd/fasthnsw"
	"github.com/cryo-zd/fasthnsw/internal/core"
	"github.com/cryo-zd/fasthnsw/internal/eval"
	"github.com/cryo-zd/fasthnsw/internal/synth"
)

func TestBuildSearchesTinyDataset(t *testing.T) {
	vectors := lineVectors(6)
	idx, err := Build(fasthnsw.Config{Dim: 1, M: 4, ConstructionL: 8, Seed: 7}, vectors)
	if err != nil {
		t.Fatalf("Build returned error: %v", err)
	}

	query := []float32{2.2}
	got, err := idx.Search(query, 3, 8)
	if err != nil {
		t.Fatalf("Search returned error: %v", err)
	}
	flat, dim, err := core.FlattenVectors(vectors, 1, fasthnsw.MetricL2)
	if err != nil {
		t.Fatalf("FlattenVectors returned error: %v", err)
	}
	want, err := core.ExactTopK(flat, dim, fasthnsw.MetricL2, query, 3)
	if err != nil {
		t.Fatalf("ExactTopK returned error: %v", err)
	}
	assertResults(t, got, want)
}

func TestBuildIsDeterministic(t *testing.T) {
	vectors := synth.ClusteredVectors(96, 4, 8)
	cfg := fasthnsw.Config{Dim: 4, M: 4, ConstructionL: 12, Seed: 19}

	left, err := Build(cfg, vectors)
	if err != nil {
		t.Fatalf("left Build returned error: %v", err)
	}
	right, err := Build(cfg, vectors)
	if err != nil {
		t.Fatalf("right Build returned error: %v", err)
	}

	var leftBytes, rightBytes bytes.Buffer
	if err := left.Save(&leftBytes); err != nil {
		t.Fatalf("left Save returned error: %v", err)
	}
	if err := right.Save(&rightBytes); err != nil {
		t.Fatalf("right Save returned error: %v", err)
	}
	if !bytes.Equal(leftBytes.Bytes(), rightBytes.Bytes()) {
		t.Fatal("baseline index differs under fixed seed")
	}
}

func TestBuildRecallOnGeneratedData(t *testing.T) {
	vectors := synth.ClusteredVectors(240, 8, 12)
	queries := synth.ClusteredQueries(24, 8, 12)
	cfg := fasthnsw.Config{Dim: 8, M: 8, ConstructionL: 24, Seed: 23}
	idx, err := Build(cfg, vectors)
	if err != nil {
		t.Fatalf("Build returned error: %v", err)
	}

	var hits int
	var total int
	for _, query := range queries {
		exact, err := core.ExactTopK(vectorsFlat(t, vectors), 8, fasthnsw.MetricL2, query, 10)
		if err != nil {
			t.Fatalf("ExactTopK returned error: %v", err)
		}
		got, err := idx.Search(query, 10, 32)
		if err != nil {
			t.Fatalf("Search returned error: %v", err)
		}
		queryHits, queryTotal := eval.CountHitsAtK(core.ResultIDs(got, 10), core.ResultIDs(exact, 10), 10)
		hits += queryHits
		total += queryTotal
	}
	if recall := float64(hits) / float64(total); recall < 0.85 {
		t.Fatalf("baseline Recall@10 = %.3f, want >= 0.85", recall)
	}
}

func TestBuildRejectsEmptyAndInvalidVectors(t *testing.T) {
	if _, err := Build(fasthnsw.Config{Dim: 2}, nil); err == nil {
		t.Fatal("Build(nil) returned nil error")
	}
	if _, err := Build(fasthnsw.Config{Dim: 2}, [][]float32{{0, 0}, {1}}); err == nil {
		t.Fatal("Build with mismatched dimensions returned nil error")
	}
	if _, err := Build(fasthnsw.Config{Dim: 2, Metric: fasthnsw.MetricCosine}, [][]float32{{0, 0}}); err == nil {
		t.Fatal("Build with cosine zero vector returned nil error")
	}
}

func lineVectors(count int) [][]float32 {
	vectors := make([][]float32, count)
	for id := range count {
		vectors[id] = []float32{float32(id)}
	}
	return vectors
}

func vectorsFlat(t *testing.T, vectors [][]float32) []float32 {
	t.Helper()
	flat, _, err := core.FlattenVectors(vectors, 0, fasthnsw.MetricL2)
	if err != nil {
		t.Fatalf("FlattenVectors returned error: %v", err)
	}
	return flat
}

func assertResults(t *testing.T, got, want []fasthnsw.Result) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("len(results) = %d, want %d: %v", len(got), len(want), got)
	}
	for i := range want {
		if got[i].ID != want[i].ID || got[i].Distance != want[i].Distance {
			t.Fatalf("result %d = %+v, want %+v", i, got[i], want[i])
		}
	}
}
