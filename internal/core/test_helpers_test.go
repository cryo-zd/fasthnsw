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
		if got[i].ID != want[i].ID {
			t.Fatalf("result %d ID = %d, want %d", i, got[i].ID, want[i].ID)
		}
		if !almostEqual(got[i].Distance, want[i].Distance) {
			t.Fatalf("result %d distance = %v, want %v", i, got[i].Distance, want[i].Distance)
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

// lineVectors returns one-dimensional points on a line. These are geometric
// fixtures for pruning and graph-construction tests, not general synthetic
// benchmark data.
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
		if len(got[sourceID]) != len(want[sourceID]) {
			t.Fatalf("len(candidates[%d]) = %d, want %d: %v", sourceID, len(got[sourceID]), len(want[sourceID]), got[sourceID])
		}
		for i := range want[sourceID] {
			if got[sourceID][i].id != want[sourceID][i].id {
				t.Fatalf("candidates[%d][%d].id = %d, want %d", sourceID, i, got[sourceID][i].id, want[sourceID][i].id)
			}
			if !almostEqual(got[sourceID][i].distance, want[sourceID][i].distance) {
				t.Fatalf("candidates[%d][%d].distance = %v, want %v", sourceID, i, got[sourceID][i].distance, want[sourceID][i].distance)
			}
		}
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

func sameIDSet(left []int, right []int) bool {
	if len(left) != len(right) {
		return false
	}
	seen := make(map[int]struct{}, len(left))
	for _, id := range left {
		seen[id] = struct{}{}
	}
	for _, id := range right {
		if _, ok := seen[id]; !ok {
			return false
		}
	}
	return true
}
