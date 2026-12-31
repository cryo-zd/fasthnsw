package core

import (
	"math"
	"testing"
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

func recallAtK(got, truth []int, k int) float64 {
	if k <= 0 {
		return 1
	}
	hits, _ := countHitsAtK(got, truth, k)
	return float64(hits) / float64(k)
}

func candidateRecall(got [][]candidate, want [][]candidate, k int) float64 {
	var hits int
	var total int
	for sourceID := range want {
		sourceHits, sourceTotal := countHitsAtK(candidateIDs(got[sourceID]), candidateIDs(want[sourceID]), k)
		hits += sourceHits
		total += sourceTotal
	}
	if total == 0 {
		return 1
	}
	return float64(hits) / float64(total)
}

// Deterministic synthetic fixtures used by recall and benchmark tests.

func uniformVectors(count int, dim int) [][]float32 {
	vectors := make([][]float32, count)
	for id := range count {
		vector := make([]float32, dim)
		for d := range dim {
			v := (id+1)*(d+5)*37 + (id%11)*17 + d*13
			vector[d] = float32(v%997) / 997
		}
		vectors[id] = vector
	}
	return vectors
}

func uniformQueries(count int, dim int) [][]float32 {
	queries := make([][]float32, count)
	for id := range count {
		query := make([]float32, dim)
		for d := range dim {
			v := (id+3)*(d+7)*29 + id*19 + d*23
			query[d] = float32(v%991) / 991
		}
		queries[id] = query
	}
	return queries
}

const (
	clusteredBaseJitter  = 0.006
	clusteredQueryJitter = 0.003
)

func clusteredVectors(count int, dim int, clusters int) [][]float32 {
	vectors := make([][]float32, count)
	for id := range count {
		cluster := id % clusters
		vector := make([]float32, dim)
		for d := range dim {
			vector[d] = clusteredCoordinate(id, d, dim, clusters, cluster, clusteredBaseJitter, 0x9e3779b97f4a7c15)
		}
		vectors[id] = vector
	}
	return vectors
}

func clusteredQueries(count int, dim int, clusters int) [][]float32 {
	queries := make([][]float32, count)
	for id := range count {
		cluster := id % clusters
		query := make([]float32, dim)
		for d := range dim {
			query[d] = clusteredCoordinate(id, d, dim, clusters, cluster, clusteredQueryJitter, 0xd1b54a32d192ed03)
		}
		queries[id] = query
	}
	return queries
}

func clusteredCoordinate(id int, dimension int, dim int, clusters int, cluster int, jitterScale float32, salt uint64) float32 {
	center := float32((cluster+1)*(dimension+2)) / float32(clusters+dim)
	jitter := (hashUnitFloat32(uint64(id), uint64(dimension), salt) - 0.5) * 2 * jitterScale
	return center + jitter
}

func hashUnitFloat32(id uint64, dimension uint64, salt uint64) float32 {
	x := salt
	x ^= id + 0x9e3779b97f4a7c15 + (x << 6) + (x >> 2)
	x ^= dimension + 0xbf58476d1ce4e5b9 + (x << 6) + (x >> 2)
	x = splitmix64(x)
	return float32(x>>40) / float32(1<<24)
}
