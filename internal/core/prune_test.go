package core

import "testing"

func TestRNGPrune(t *testing.T) {
	t.Run("keeps candidates without dominance", func(t *testing.T) {
		flat, dim, err := FlattenVectors([][]float32{
			{0, 0},
			{1, 0},
			{0, 1},
		}, 0, MetricL2)
		if err != nil {
			t.Fatalf("FlattenVectors returned error: %v", err)
		}
		got, err := rngPrune(0, []candidate{{id: 1}, {id: 2}}, 4, flat, dim, MetricL2)
		if err != nil {
			t.Fatalf("rngPrune returned error: %v", err)
		}
		assertCandidateList(t, got, []candidate{{id: 1, distance: 1}, {id: 2, distance: 1}})
	})

	t.Run("removes dominated candidate", func(t *testing.T) {
		flat, dim, err := FlattenVectors([][]float32{{0, 0}, {1, 0}, {2, 0}}, 0, MetricL2)
		if err != nil {
			t.Fatalf("FlattenVectors returned error: %v", err)
		}
		got, err := rngPrune(0, []candidate{{id: 2}, {id: 1}}, 4, flat, dim, MetricL2)
		if err != nil {
			t.Fatalf("rngPrune returned error: %v", err)
		}
		assertCandidateList(t, got, []candidate{{id: 1, distance: 1}})
	})

	t.Run("honors max degree", func(t *testing.T) {
		flat, dim, err := FlattenVectors([][]float32{{0}, {1}, {-1}, {2}}, 0, MetricL2)
		if err != nil {
			t.Fatalf("FlattenVectors returned error: %v", err)
		}
		got, err := rngPrune(0, []candidate{{id: 3}, {id: 2}, {id: 1}}, 1, flat, dim, MetricL2)
		if err != nil {
			t.Fatalf("rngPrune returned error: %v", err)
		}
		assertCandidateList(t, got, []candidate{{id: 1, distance: 1}})
	})
}

func TestPruneNormalizesSelfDuplicatesAndStaleDistances(t *testing.T) {
	flat, dim, err := FlattenVectors([][]float32{{0}, {1}, {2}}, 0, MetricL2)
	if err != nil {
		t.Fatalf("FlattenVectors returned error: %v", err)
	}
	got, err := rngPrune(0, []candidate{
		{id: 0, distance: -1},
		{id: 2, distance: 0},
		{id: 1, distance: 99},
		{id: 1, distance: 100},
	}, 4, flat, dim, MetricL2)
	if err != nil {
		t.Fatalf("rngPrune returned error: %v", err)
	}
	assertCandidateList(t, got, []candidate{{id: 1, distance: 1}})
}

func TestAlphaPruneCanBeLessAggressiveThanRNG(t *testing.T) {
	flat, dim, err := FlattenVectors([][]float32{
		{0, 0},
		{1, 0},
		{1, 1},
	}, 0, MetricL2)
	if err != nil {
		t.Fatalf("FlattenVectors returned error: %v", err)
	}
	candidates := []candidate{{id: 1}, {id: 2}}
	rng, err := rngPrune(0, candidates, 4, flat, dim, MetricL2)
	if err != nil {
		t.Fatalf("rngPrune returned error: %v", err)
	}
	alpha60, err := alphaPrune(0, candidates, 4, 60, flat, dim, MetricL2)
	if err != nil {
		t.Fatalf("alphaPrune(60) returned error: %v", err)
	}
	alpha120, err := alphaPrune(0, candidates, 4, 120, flat, dim, MetricL2)
	if err != nil {
		t.Fatalf("alphaPrune(120) returned error: %v", err)
	}
	assertCandidateList(t, rng, []candidate{{id: 1, distance: 1}})
	assertCandidateList(t, alpha60, rng)
	assertCandidateList(t, alpha120, []candidate{{id: 1, distance: 1}, {id: 2, distance: 2}})
}

func TestBuildPrunedLayer(t *testing.T) {
	t.Run("from exact candidates", func(t *testing.T) {
		flat, dim, err := FlattenVectors([][]float32{
			{0, 0},
			{1, 0},
			{0, 1},
		}, 0, MetricL2)
		if err != nil {
			t.Fatalf("FlattenVectors returned error: %v", err)
		}
		candidates, err := exactCandidates(flat, dim, MetricL2, 2, 1)
		if err != nil {
			t.Fatalf("exactCandidates returned error: %v", err)
		}
		got, err := buildPrunedLayer(candidates, 2, rngPruneMode(), flat, dim, MetricL2, 1)
		if err != nil {
			t.Fatalf("buildPrunedLayer returned error: %v", err)
		}
		assertAdjacency(t, got, [][]int{
			{1, 2},
			{0},
			{0},
		})
	})

	t.Run("adds reverse edges", func(t *testing.T) {
		flat, dim, err := FlattenVectors([][]float32{{0}, {1}, {10}}, 0, MetricL2)
		if err != nil {
			t.Fatalf("FlattenVectors returned error: %v", err)
		}
		got, err := buildPrunedLayer([][]candidate{{{id: 1}}, nil, nil}, 2, rngPruneMode(), flat, dim, MetricL2, 1)
		if err != nil {
			t.Fatalf("buildPrunedLayer returned error: %v", err)
		}
		assertAdjacency(t, got, [][]int{
			{1},
			{0},
			nil,
		})
	})

	t.Run("enforces max degree after reverse merge", func(t *testing.T) {
		flat, dim, err := FlattenVectors([][]float32{{0, 0}, {1, 0}, {-1, 0}, {0, 1}}, 0, MetricL2)
		if err != nil {
			t.Fatalf("FlattenVectors returned error: %v", err)
		}
		candidates := [][]candidate{nil, {{id: 0}}, {{id: 0}}, {{id: 0}}}
		got, err := buildPrunedLayer(candidates, 1, rngPruneMode(), flat, dim, MetricL2, 1)
		if err != nil {
			t.Fatalf("buildPrunedLayer returned error: %v", err)
		}
		for sourceID, neighbors := range got {
			if len(neighbors) > 1 {
				t.Fatalf("len(adjacency[%d]) = %d, want <= 1: %v", sourceID, len(neighbors), neighbors)
			}
		}
	})
}

func assertCandidateList(t *testing.T, got, want []candidate) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("len(candidates) = %d, want %d: got %v", len(got), len(want), got)
	}
	for i := range want {
		if got[i].id != want[i].id {
			t.Fatalf("candidate %d id = %d, want %d", i, got[i].id, want[i].id)
		}
		if !almostEqual(got[i].distance, want[i].distance) {
			t.Fatalf("candidate %d distance = %v, want %v", i, got[i].distance, want[i].distance)
		}
	}
}

func assertAdjacency(t *testing.T, got, want [][]int) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("len(adjacency) = %d, want %d: %v", len(got), len(want), got)
	}
	for sourceID := range want {
		if len(got[sourceID]) != len(want[sourceID]) {
			t.Fatalf("len(adjacency[%d]) = %d, want %d: %v", sourceID, len(got[sourceID]), len(want[sourceID]), got[sourceID])
		}
		for i := range want[sourceID] {
			if got[sourceID][i] != want[sourceID][i] {
				t.Fatalf("adjacency[%d][%d] = %d, want %d", sourceID, i, got[sourceID][i], want[sourceID][i])
			}
		}
	}
}
