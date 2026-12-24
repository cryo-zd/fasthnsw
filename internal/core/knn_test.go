package core

import "testing"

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
