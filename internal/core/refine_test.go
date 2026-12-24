package core

import "testing"

func TestOptKCNARefreshesCandidatesThroughGraphSearch(t *testing.T) {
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
}

func TestOptKCNAOutputsSortedCandidatesWithoutSelf(t *testing.T) {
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

	got, err := optKCNA(candidates, optKCNAConfig{
		CandidateK:   2,
		SearchEf:     3,
		MaxDegree:    2,
		AlphaDegrees: 90,
	}, flat, dim, MetricL2)
	if err != nil {
		t.Fatalf("optKCNA returned error: %v", err)
	}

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

func TestOptKCNAPreservesOrImprovesCandidateRecall(t *testing.T) {
	flat, dim, err := FlattenVectors(lineVectors(48), 0, MetricL2)
	if err != nil {
		t.Fatalf("FlattenVectors returned error: %v", err)
	}
	initial, err := approximateKNNGCandidates(flat, dim, MetricL2, 4, 5, 2, 1)
	if err != nil {
		t.Fatalf("approximateKNNGCandidates returned error: %v", err)
	}
	exact, err := exactCandidates(flat, dim, MetricL2, 6, 1)
	if err != nil {
		t.Fatalf("exactCandidates returned error: %v", err)
	}

	refreshed, err := optKCNA(initial, optKCNAConfig{
		CandidateK:   6,
		SearchEf:     8,
		MaxDegree:    6,
		AlphaDegrees: 90,
	}, flat, dim, MetricL2)
	if err != nil {
		t.Fatalf("optKCNA returned error: %v", err)
	}

	before := candidateRecall(initial, exact, 6)
	after := candidateRecall(refreshed, exact, 6)
	if after < before {
		t.Fatalf("candidate recall decreased from %.3f to %.3f", before, after)
	}
}

func TestOptKCNARejectsInvalidInput(t *testing.T) {
	tests := []struct {
		name       string
		candidates [][]candidate
		cfg        optKCNAConfig
		vectors    []float32
		dim        int
		metric     Metric
	}{
		{name: "bad CandidateK", candidates: make([][]candidate, 2), cfg: optKCNAConfig{CandidateK: 0, SearchEf: 1, MaxDegree: 1, AlphaDegrees: 60}, vectors: []float32{0, 1}, dim: 1, metric: MetricL2},
		{name: "bad SearchEf", candidates: make([][]candidate, 2), cfg: optKCNAConfig{CandidateK: 2, SearchEf: 1, MaxDegree: 1, AlphaDegrees: 60}, vectors: []float32{0, 1}, dim: 1, metric: MetricL2},
		{name: "bad MaxDegree", candidates: make([][]candidate, 2), cfg: optKCNAConfig{CandidateK: 1, SearchEf: 1, MaxDegree: 0, AlphaDegrees: 60}, vectors: []float32{0, 1}, dim: 1, metric: MetricL2},
		{name: "bad alpha", candidates: make([][]candidate, 2), cfg: optKCNAConfig{CandidateK: 1, SearchEf: 1, MaxDegree: 1, AlphaDegrees: 59}, vectors: []float32{0, 1}, dim: 1, metric: MetricL2},
		{name: "bad workers", candidates: make([][]candidate, 2), cfg: optKCNAConfig{CandidateK: 1, SearchEf: 1, MaxDegree: 1, AlphaDegrees: 60, Workers: -1}, vectors: []float32{0, 1}, dim: 1, metric: MetricL2},
		{name: "bad metric", candidates: make([][]candidate, 2), cfg: optKCNAConfig{CandidateK: 1, SearchEf: 1, MaxDegree: 1, AlphaDegrees: 60}, vectors: []float32{0, 1}, dim: 1, metric: Metric(99)},
		{name: "bad dim", candidates: make([][]candidate, 2), cfg: optKCNAConfig{CandidateK: 1, SearchEf: 1, MaxDegree: 1, AlphaDegrees: 60}, vectors: []float32{0, 1}, dim: 0, metric: MetricL2},
		{name: "unaligned storage", candidates: make([][]candidate, 1), cfg: optKCNAConfig{CandidateK: 1, SearchEf: 1, MaxDegree: 1, AlphaDegrees: 60}, vectors: []float32{0, 1, 2}, dim: 2, metric: MetricL2},
		{name: "bad candidate count", candidates: nil, cfg: optKCNAConfig{CandidateK: 1, SearchEf: 1, MaxDegree: 1, AlphaDegrees: 60}, vectors: []float32{0, 1}, dim: 1, metric: MetricL2},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if _, err := optKCNA(tt.candidates, tt.cfg, tt.vectors, tt.dim, tt.metric); err == nil {
				t.Fatal("optKCNA returned nil error")
			}
		})
	}
}

func TestOptKCNARejectsBadCandidateID(t *testing.T) {
	_, err := optKCNA([][]candidate{{{id: 2}}, nil}, optKCNAConfig{
		CandidateK:   1,
		SearchEf:     1,
		MaxDegree:    1,
		AlphaDegrees: 60,
	}, []float32{0, 1}, 1, MetricL2)
	if err == nil {
		t.Fatal("optKCNA returned nil error")
	}
}

func TestRefineCandidatesStopsWhenQualityRequirementIsMet(t *testing.T) {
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
	if stats.Iterations != 0 {
		t.Fatalf("iterations = %d, want 0 when initial quality meets requirement", stats.Iterations)
	}
	if stats.InitialRecall < 0.98 || stats.FinalRecall < 0.98 {
		t.Fatalf("recall stats = %+v, want both >= 0.98", stats)
	}
	assertCandidates(t, got, candidates)
}

func TestRefineCandidatesUsesIterationsAsMaximumCap(t *testing.T) {
	flat, dim, err := FlattenVectors(lineVectors(48), 0, MetricL2)
	if err != nil {
		t.Fatalf("FlattenVectors returned error: %v", err)
	}
	candidates := make([][]candidate, len(flat)/dim)

	_, stats, err := refineCandidatesUntilRecall(candidates, optKCNAConfig{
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
		t.Fatalf("iterations = %d, want exactly the max cap 1", stats.Iterations)
	}
}

func TestAcquireCandidatesByGraphSearchDropsSelfAndKeepsNearest(t *testing.T) {
	flat, dim, err := FlattenVectors(lineVectors(5), 0, MetricL2)
	if err != nil {
		t.Fatalf("FlattenVectors returned error: %v", err)
	}
	adjacency := completeLayer(5)

	got := acquireCandidatesByGraphSearch(adjacency, flat, dim, MetricL2, 2, 5, 1)
	assertCandidateList(t, got[2], []candidate{
		{id: 1, distance: 1},
		{id: 3, distance: 1},
	})

	parallel := acquireCandidatesByGraphSearch(adjacency, flat, dim, MetricL2, 2, 5, 4)
	assertCandidateList(t, parallel[2], got[2])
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

	want := [][]candidate{
		{{id: 1, distance: 1}, {id: 3, distance: 4}},
		{{id: 0, distance: 1}, {id: 2, distance: 4}},
		{{id: 1, distance: 4}, {id: 0, distance: 9}},
		{{id: 0, distance: 4}, {id: 1, distance: 5}},
	}
	assertCandidates(t, got, want)
}

func TestExactCandidatesExcludesSelfAndTruncatesK(t *testing.T) {
	flat, dim, err := FlattenVectors([][]float32{
		{0},
		{1},
		{2},
	}, 0, MetricL2)
	if err != nil {
		t.Fatalf("FlattenVectors returned error: %v", err)
	}

	got, err := exactCandidates(flat, dim, MetricL2, 10, 1)
	if err != nil {
		t.Fatalf("exactCandidates returned error: %v", err)
	}
	if len(got) != 3 {
		t.Fatalf("len(got) = %d, want 3", len(got))
	}
	for sourceID, candidates := range got {
		if len(candidates) != 2 {
			t.Fatalf("len(got[%d]) = %d, want 2", sourceID, len(candidates))
		}
		for _, candidate := range candidates {
			if candidate.id == sourceID {
				t.Fatalf("got[%d] contains self candidate: %+v", sourceID, candidates)
			}
		}
	}
}

func TestExactCandidatesTieBreaksByID(t *testing.T) {
	flat, dim, err := FlattenVectors([][]float32{
		{0},
		{-1},
		{1},
	}, 0, MetricL2)
	if err != nil {
		t.Fatalf("FlattenVectors returned error: %v", err)
	}

	got, err := exactCandidates(flat, dim, MetricL2, 2, 1)
	if err != nil {
		t.Fatalf("exactCandidates returned error: %v", err)
	}
	want := [][]candidate{
		{{id: 1, distance: 1}, {id: 2, distance: 1}},
		{{id: 0, distance: 1}, {id: 2, distance: 4}},
		{{id: 0, distance: 1}, {id: 1, distance: 4}},
	}
	assertCandidates(t, got, want)
}

func TestExactCandidatesEmptyAndSingleVector(t *testing.T) {
	got, err := exactCandidates(nil, 2, MetricL2, 3, 1)
	if err != nil {
		t.Fatalf("exactCandidates empty returned error: %v", err)
	}
	if len(got) != 0 {
		t.Fatalf("len(empty candidates) = %d, want 0", len(got))
	}

	flat, dim, err := FlattenVectors([][]float32{{1, 2}}, 0, MetricL2)
	if err != nil {
		t.Fatalf("FlattenVectors returned error: %v", err)
	}
	got, err = exactCandidates(flat, dim, MetricL2, 3, 1)
	if err != nil {
		t.Fatalf("exactCandidates single returned error: %v", err)
	}
	if len(got) != 1 || len(got[0]) != 0 {
		t.Fatalf("single-vector candidates = %v, want one empty list", got)
	}
}

func TestExactCandidatesRejectsInvalidInput(t *testing.T) {
	tests := []struct {
		name    string
		vectors []float32
		dim     int
		k       int
	}{
		{name: "bad dim", vectors: []float32{1, 2}, dim: 0, k: 1},
		{name: "unaligned storage", vectors: []float32{1, 2, 3}, dim: 2, k: 1},
		{name: "bad k", vectors: []float32{1, 2}, dim: 2, k: 0},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if _, err := exactCandidates(tt.vectors, tt.dim, MetricL2, tt.k, 1); err == nil {
				t.Fatal("exactCandidates returned nil error")
			}
		})
	}
}

func TestExactCandidatesCosineUsesNormalizedVectors(t *testing.T) {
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
	want := [][]candidate{
		{{id: 1, distance: 0}, {id: 2, distance: 1}},
		{{id: 0, distance: 0}, {id: 2, distance: 1}},
		{{id: 0, distance: 1}, {id: 1, distance: 1}},
	}
	assertCandidates(t, got, want)
}

func TestApproximateKNNGCandidatesAreBoundedSortedAndDeterministic(t *testing.T) {
	flat, dim, err := FlattenVectors(lineVectors(64), 0, MetricL2)
	if err != nil {
		t.Fatalf("FlattenVectors returned error: %v", err)
	}

	left, err := approximateKNNGCandidates(flat, dim, MetricL2, 6, 42, 4, 1)
	if err != nil {
		t.Fatalf("approximateKNNGCandidates returned error: %v", err)
	}
	right, err := approximateKNNGCandidates(flat, dim, MetricL2, 6, 42, 4, 1)
	if err != nil {
		t.Fatalf("approximateKNNGCandidates second run returned error: %v", err)
	}
	assertCandidates(t, left, right)

	for sourceID, candidates := range left {
		if len(candidates) > 6 {
			t.Fatalf("len(candidates[%d]) = %d, want <= 6", sourceID, len(candidates))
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
}

func TestApproximateKNNGCandidatesRecallAgainstExact(t *testing.T) {
	flat, dim, err := FlattenVectors(lineVectors(80), 0, MetricL2)
	if err != nil {
		t.Fatalf("FlattenVectors returned error: %v", err)
	}
	approx, err := approximateKNNGCandidates(flat, dim, MetricL2, 8, 7, 6, 1)
	if err != nil {
		t.Fatalf("approximateKNNGCandidates returned error: %v", err)
	}
	exact, err := exactCandidates(flat, dim, MetricL2, 8, 1)
	if err != nil {
		t.Fatalf("exactCandidates returned error: %v", err)
	}

	recall := candidateRecall(approx, exact, 8)
	if recall < 0.70 {
		t.Fatalf("candidate recall = %.3f, want >= 0.70", recall)
	}
}

func TestCandidateBuildersAreDeterministicAcrossWorkerCounts(t *testing.T) {
	flat, dim, err := FlattenVectors(lineVectors(96), 0, MetricL2)
	if err != nil {
		t.Fatalf("FlattenVectors returned error: %v", err)
	}

	exactSequential, err := exactCandidates(flat, dim, MetricL2, 8, 1)
	if err != nil {
		t.Fatalf("exactCandidates sequential returned error: %v", err)
	}
	exactParallel, err := exactCandidates(flat, dim, MetricL2, 8, 4)
	if err != nil {
		t.Fatalf("exactCandidates parallel returned error: %v", err)
	}
	assertCandidates(t, exactParallel, exactSequential)

	approxSequential, err := approximateKNNGCandidates(flat, dim, MetricL2, 8, 7, 4, 1)
	if err != nil {
		t.Fatalf("approximateKNNGCandidates sequential returned error: %v", err)
	}
	approxParallel, err := approximateKNNGCandidates(flat, dim, MetricL2, 8, 7, 4, 4)
	if err != nil {
		t.Fatalf("approximateKNNGCandidates parallel returned error: %v", err)
	}
	assertCandidates(t, approxParallel, approxSequential)
}

func TestInitialApproxNeighborIDsUseSeed(t *testing.T) {
	leftCollector := newCandidateIDCollector(128, 12)
	rightCollector := newCandidateIDCollector(128, 12)
	left := initialApproxNeighborIDs(128, 5, 12, 1, &leftCollector)
	right := initialApproxNeighborIDs(128, 5, 12, 2, &rightCollector)
	if sameIDSet(left, right) {
		t.Fatal("initialApproxNeighborIDs returned identical sets for different seeds")
	}
}

func TestCandidateIDCollectorDeduplicatesAndExcludesSource(t *testing.T) {
	collector := newCandidateIDCollector(8, 4)
	collector.reset()

	collector.add(1, 2)
	collector.add(1, 2)
	collector.add(2, 2)
	collector.addCandidates(2, []candidate{{id: 3}, {id: 3}, {id: 2}, {id: 4}})

	want := []int{1, 3, 4}
	if len(collector.ids) != len(want) {
		t.Fatalf("collector ids = %v, want %v", collector.ids, want)
	}
	for i, id := range want {
		if collector.ids[i] != id {
			t.Fatalf("collector ids = %v, want %v", collector.ids, want)
		}
	}
}
