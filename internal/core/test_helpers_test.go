package core

import (
	"math"
	"testing"

	"github.com/cryo-zd/fasthnsw/internal/eval"
)

func almostEqual(got, want float32) bool {
	return math.Abs(float64(got-want)) < 1e-6
}

func assertResults(t *testing.T, got, want []Result) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("len(results) = %d, want %d: %v", len(got), len(want), got)
	}
	for i := range want {
		if got[i].ID != want[i].ID || !almostEqual(got[i].Distance, want[i].Distance) {
			t.Fatalf("result %d = %+v, want %+v", i, got[i], want[i])
		}
	}
}

func mustBuildIndex(t *testing.T, cfg Config, vectors [][]float32) *Index {
	t.Helper()
	idx, err := New(cfg)
	if err != nil {
		t.Fatalf("New returned error: %v", err)
	}
	if err := idx.Build(vectors); err != nil {
		t.Fatalf("Build returned error: %v", err)
	}
	return idx
}

func lineVectors(count int) [][]float32 {
	vectors := make([][]float32, count)
	for id := range count {
		vectors[id] = []float32{float32(id)}
	}
	return vectors
}

func assertCandidates(t *testing.T, got, want [][]candidate) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("len(candidates) = %d, want %d: %v", len(got), len(want), got)
	}
	for sourceID := range want {
		assertCandidateList(t, got[sourceID], want[sourceID])
	}
}

func candidateRecall(got [][]candidate, want [][]candidate, k int) float64 {
	var hits int
	var total int
	for sourceID := range want {
		sourceHits, sourceTotal := eval.CountHitsAtK(candidateIDs(got[sourceID]), candidateIDs(want[sourceID]), k)
		hits += sourceHits
		total += sourceTotal
	}
	if total == 0 {
		return 1
	}
	return float64(hits) / float64(total)
}
