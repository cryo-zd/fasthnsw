package core

import "testing"

func TestOptKCNARefreshesCandidates(t *testing.T) {
	flat, dim, err := FlattenVectors([][]float32{
		{0},
		{1},
		{2},
	}, 0, MetricL2)
	if err != nil {
		t.Fatalf("FlattenVectors returned error: %v", err)
	}
	candidates := [][]candidate{
		{{id: 1}},
		{{id: 2}},
		nil,
	}
	got, err := optKCNA(candidates, optKCNAConfig{
		CandidateK:   2,
		SearchEf:     3,
		MaxDegree:    2,
		AlphaDegrees: 120,
	}, flat, dim, MetricL2)
	if err != nil {
		t.Fatalf("optKCNA returned error: %v", err)
	}
	assertCandidateList(t, got[0], []candidate{
		{id: 1, distance: 1},
		{id: 2, distance: 4},
	})
	for sourceID, sourceCandidates := range got {
		if len(sourceCandidates) > 2 {
			t.Fatalf("len(candidates[%d]) = %d, want <= 2", sourceID, len(sourceCandidates))
		}
		for i, next := range sourceCandidates {
			if next.id == sourceID {
				t.Fatalf("candidates[%d] contains self: %v", sourceID, sourceCandidates)
			}
			if i > 0 && betterCandidate(next, sourceCandidates[i-1]) {
				t.Fatalf("candidates[%d] not sorted: %v", sourceID, sourceCandidates)
			}
		}
	}
}

func TestOptKCNADoesNotBridgeDisconnectedComponents(t *testing.T) {
	flat, dim, err := FlattenVectors([][]float32{
		{0},
		{1},
		{10},
		{11},
	}, 0, MetricL2)
	if err != nil {
		t.Fatalf("FlattenVectors returned error: %v", err)
	}
	candidates := [][]candidate{
		{{id: 1}},
		{{id: 0}},
		{{id: 3}},
		{{id: 2}},
	}
	got, err := optKCNA(candidates, optKCNAConfig{
		CandidateK:   3,
		SearchEf:     4,
		MaxDegree:    2,
		AlphaDegrees: 120,
	}, flat, dim, MetricL2)
	if err != nil {
		t.Fatalf("optKCNA returned error: %v", err)
	}
	assertCandidateList(t, got[0], []candidate{{id: 1, distance: 1}})
	assertCandidateList(t, got[2], []candidate{{id: 3, distance: 1}})
}

func TestRefineCandidatesStoppingRule(t *testing.T) {
	t.Run("stops when quality is met", func(t *testing.T) {
		flat, dim, err := FlattenVectors(lineVectors(32), 0, MetricL2)
		if err != nil {
			t.Fatalf("FlattenVectors returned error: %v", err)
		}
		candidates, err := exactCandidates(flat, dim, MetricL2, 4, 1)
		if err != nil {
			t.Fatalf("exactCandidates returned error: %v", err)
		}
		got, stats, err := refineCandidatesUntilRecall(candidates, optKCNAConfig{
			CandidateK:   4,
			SearchEf:     6,
			MaxDegree:    4,
			AlphaDegrees: 90,
		}, candidateQualityConfig{
			TargetRecall: 0.98,
			Controls:     16,
			Seed:         12,
			K:            4,
		}, flat, dim, MetricL2, 5)
		if err != nil {
			t.Fatalf("refineCandidatesUntilRecall returned error: %v", err)
		}
		if stats.Iterations != 0 || stats.InitialRecall < 0.98 || stats.FinalRecall < 0.98 {
			t.Fatalf("stats = %+v, want zero iterations and recall >= 0.98", stats)
		}
		assertCandidates(t, got, candidates)
	})

	t.Run("respects iteration cap", func(t *testing.T) {
		flat, dim, err := FlattenVectors(lineVectors(48), 0, MetricL2)
		if err != nil {
			t.Fatalf("FlattenVectors returned error: %v", err)
		}
		_, stats, err := refineCandidatesUntilRecall(make([][]candidate, len(flat)/dim), optKCNAConfig{
			CandidateK:   8,
			SearchEf:     8,
			MaxDegree:    4,
			AlphaDegrees: 90,
		}, candidateQualityConfig{
			TargetRecall: 1,
			Controls:     24,
			Seed:         19,
			K:            8,
		}, flat, dim, MetricL2, 1)
		if err != nil {
			t.Fatalf("refineCandidatesUntilRecall returned error: %v", err)
		}
		if stats.Iterations != 1 {
			t.Fatalf("iterations = %d, want 1", stats.Iterations)
		}
	})
}

func TestAcquireCandidatesByGraphSearch(t *testing.T) {
	flat, dim, err := FlattenVectors(lineVectors(5), 0, MetricL2)
	if err != nil {
		t.Fatalf("FlattenVectors returned error: %v", err)
	}
	got := acquireCandidatesByGraphSearch(completeLayer(5), flat, dim, MetricL2, 2, 5, 1)
	assertCandidateList(t, got[2], []candidate{
		{id: 1, distance: 1},
		{id: 3, distance: 1},
	})
}

func TestEstimateCandidateRecallUsesFixedControls(t *testing.T) {
	flat, dim, err := FlattenVectors(lineVectors(20), 0, MetricL2)
	if err != nil {
		t.Fatalf("FlattenVectors returned error: %v", err)
	}
	candidates, err := exactCandidates(flat, dim, MetricL2, 4, 1)
	if err != nil {
		t.Fatalf("exactCandidates returned error: %v", err)
	}
	cfg := candidateQualityConfig{
		TargetRecall: 0.98,
		ControlIDs:   []int{1, 3, 5, 7},
		Seed:         1,
		K:            4,
	}
	left, err := estimateCandidateRecall(candidates, cfg, flat, dim, MetricL2)
	if err != nil {
		t.Fatalf("estimateCandidateRecall returned error: %v", err)
	}
	cfg.Seed = 99
	right, err := estimateCandidateRecall(candidates, cfg, flat, dim, MetricL2)
	if err != nil {
		t.Fatalf("estimateCandidateRecall second run returned error: %v", err)
	}
	if left != right {
		t.Fatalf("fixed-control recall = %v and %v, want equal", left, right)
	}
}

func TestExactCandidates(t *testing.T) {
	t.Run("L2 ordering", func(t *testing.T) {
		flat, dim, err := FlattenVectors([][]float32{
			{0, 0},
			{1, 0},
			{3, 0},
			{0, 2},
		}, 0, MetricL2)
		if err != nil {
			t.Fatalf("FlattenVectors returned error: %v", err)
		}
		got, err := exactCandidates(flat, dim, MetricL2, 2, 1)
		if err != nil {
			t.Fatalf("exactCandidates returned error: %v", err)
		}
		assertCandidates(t, got, [][]candidate{
			{{id: 1, distance: 1}, {id: 3, distance: 4}},
			{{id: 0, distance: 1}, {id: 2, distance: 4}},
			{{id: 1, distance: 4}, {id: 0, distance: 9}},
			{{id: 0, distance: 4}, {id: 1, distance: 5}},
		})
	})

	t.Run("tie breaks by id", func(t *testing.T) {
		flat, dim, err := FlattenVectors([][]float32{{0}, {-1}, {1}}, 0, MetricL2)
		if err != nil {
			t.Fatalf("FlattenVectors returned error: %v", err)
		}
		got, err := exactCandidates(flat, dim, MetricL2, 2, 1)
		if err != nil {
			t.Fatalf("exactCandidates returned error: %v", err)
		}
		assertCandidates(t, got, [][]candidate{
			{{id: 1, distance: 1}, {id: 2, distance: 1}},
			{{id: 0, distance: 1}, {id: 2, distance: 4}},
			{{id: 0, distance: 1}, {id: 1, distance: 4}},
		})
	})

	t.Run("excludes self and truncates k", func(t *testing.T) {
		flat, dim, err := FlattenVectors([][]float32{{0}, {1}, {2}}, 0, MetricL2)
		if err != nil {
			t.Fatalf("FlattenVectors returned error: %v", err)
		}
		got, err := exactCandidates(flat, dim, MetricL2, 10, 1)
		if err != nil {
			t.Fatalf("exactCandidates returned error: %v", err)
		}
		for sourceID, candidates := range got {
			if len(candidates) != len(got)-1 {
				t.Fatalf("len(got[%d]) = %d, want %d", sourceID, len(candidates), len(got)-1)
			}
			for _, candidate := range candidates {
				if candidate.id == sourceID {
					t.Fatalf("got[%d] contains self candidate: %+v", sourceID, candidates)
				}
			}
		}
	})

	t.Run("cosine uses normalized vectors", func(t *testing.T) {
		flat, dim, err := FlattenVectors([][]float32{
			{10, 0},
			{1, 0},
			{0, 1},
		}, 0, MetricCosine)
		if err != nil {
			t.Fatalf("FlattenVectors returned error: %v", err)
		}
		got, err := exactCandidates(flat, dim, MetricCosine, 2, 1)
		if err != nil {
			t.Fatalf("exactCandidates returned error: %v", err)
		}
		assertCandidates(t, got, [][]candidate{
			{{id: 1, distance: 0}, {id: 2, distance: 1}},
			{{id: 0, distance: 0}, {id: 2, distance: 1}},
			{{id: 0, distance: 1}, {id: 1, distance: 1}},
		})
	})
}

func TestApproximateKNNGCandidates(t *testing.T) {
	flat, dim, err := FlattenVectors(lineVectors(80), 0, MetricL2)
	if err != nil {
		t.Fatalf("FlattenVectors returned error: %v", err)
	}
	left, err := approximateKNNGCandidates(flat, dim, MetricL2, 8, 7, 6, 1)
	if err != nil {
		t.Fatalf("approximateKNNGCandidates returned error: %v", err)
	}
	right, err := approximateKNNGCandidates(flat, dim, MetricL2, 8, 7, 6, 1)
	if err != nil {
		t.Fatalf("approximateKNNGCandidates second run returned error: %v", err)
	}
	assertCandidates(t, left, right)
	for sourceID, candidates := range left {
		if len(candidates) > 8 {
			t.Fatalf("len(candidates[%d]) = %d, want <= 8", sourceID, len(candidates))
		}
		for i, candidate := range candidates {
			if candidate.id == sourceID {
				t.Fatalf("candidates[%d] contains self: %v", sourceID, candidates)
			}
			if i > 0 && betterCandidate(candidate, candidates[i-1]) {
				t.Fatalf("candidates[%d] not sorted: %v", sourceID, candidates)
			}
		}
	}

	exact, err := exactCandidates(flat, dim, MetricL2, 8, 1)
	if err != nil {
		t.Fatalf("exactCandidates returned error: %v", err)
	}
	if recall := candidateRecall(left, exact, 8); recall < 0.70 {
		t.Fatalf("candidate recall = %.3f, want >= 0.70", recall)
	}
}
