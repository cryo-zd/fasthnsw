package core

import (
	"errors"
	"testing"
)

func TestSearchCompleteGraphMatchesExactTopK(t *testing.T) {
	vectors := [][]float32{
		{0, 0},
		{1, 0},
		{2, 0},
		{3, 0},
	}
	idx := newTestIndexWithGraph(t, MetricL2, vectors, [][][]int{completeLayer(len(vectors))}, 3, 0)

	got, err := idx.Search([]float32{0.1, 0}, 2, 4)
	if err != nil {
		t.Fatalf("Search returned error: %v", err)
	}
	want, err := ExactTopK(idx.vectors, idx.dim, idx.cfg.Metric, []float32{0.1, 0}, 2)
	if err != nil {
		t.Fatalf("ExactTopK returned error: %v", err)
	}
	assertResults(t, got, want)
}

func TestSearchTieBreaksByID(t *testing.T) {
	vectors := [][]float32{
		{1, 0},
		{-1, 0},
	}
	idx := newTestIndexWithGraph(t, MetricL2, vectors, [][][]int{completeLayer(len(vectors))}, 1, 0)

	got, err := idx.Search([]float32{0, 0}, 2, 2)
	if err != nil {
		t.Fatalf("Search returned error: %v", err)
	}

	want := []Result{
		{ID: 0, Distance: 1},
		{ID: 1, Distance: 1},
	}
	assertResults(t, got, want)
}

func TestSearchUsesUpperLayerGreedyDescent(t *testing.T) {
	vectors := [][]float32{
		{0, 0},
		{10, 0},
		{1, 0},
	}
	layers := [][][]int{
		{
			{2},
			nil,
			{0},
		},
		{
			nil,
			{2},
			nil,
		},
	}
	idx := newTestIndexWithGraph(t, MetricL2, vectors, layers, 1, 1)

	got, err := idx.Search([]float32{0, 0}, 1, 2)
	if err != nil {
		t.Fatalf("Search returned error: %v", err)
	}
	want := []Result{{ID: 0, Distance: 0}}
	assertResults(t, got, want)
}

func TestSearchRejectsCosineZeroQueryBeforeGraphCheck(t *testing.T) {
	idx, err := New(Config{Metric: MetricCosine, Dim: 2})
	if err != nil {
		t.Fatalf("New returned error: %v", err)
	}

	_, err = idx.Search([]float32{0, 0}, 1, 1)
	if err == nil {
		t.Fatal("Search returned nil error")
	}
	if errors.Is(err, ErrIndexNotBuilt) {
		t.Fatalf("Search returned graph error before cosine query validation: %v", err)
	}
}

func newTestIndexWithGraph(t *testing.T, metric Metric, vectors [][]float32, layers [][][]int, entryPoint int, maxLayer int) *Index {
	t.Helper()

	idx, err := New(Config{Metric: metric, Dim: len(vectors[0])})
	if err != nil {
		t.Fatalf("New returned error: %v", err)
	}
	err = idx.Build(vectors)
	if err != nil {
		t.Fatalf("Build returned error: %v", err)
	}

	idx.layers = layers
	idx.entryPoint = entryPoint
	idx.maxLayer = maxLayer
	idx.graphReady = true

	return idx
}

func completeLayer(count int) [][]int {
	layer := make([][]int, count)
	for id := range count {
		for neighborID := range count {
			if neighborID != id {
				layer[id] = append(layer[id], neighborID)
			}
		}
	}
	return layer
}

func TestResultMinHeapPopsNearestFirst(t *testing.T) {
	candidates := resultMinHeap{
		{ID: 2, Distance: 0.5},
		{ID: 1, Distance: 0.5},
		{ID: 3, Distance: 0.1},
	}
	candidates.init()

	want := []Result{
		{ID: 3, Distance: 0.1},
		{ID: 1, Distance: 0.5},
		{ID: 2, Distance: 0.5},
	}
	for i, expected := range want {
		got := candidates.pop()
		if got != expected {
			t.Fatalf("pop %d = %+v, want %+v", i, got, expected)
		}
	}
}

func TestResultMaxHeapPopsWorstFirst(t *testing.T) {
	results := resultMaxHeap{
		{ID: 1, Distance: 0.5},
		{ID: 2, Distance: 0.5},
		{ID: 3, Distance: 0.1},
	}
	results.init()

	got := results.pop()
	want := Result{ID: 2, Distance: 0.5}
	if got != want {
		t.Fatalf("first pop = %+v, want worst result %+v", got, want)
	}
}

func TestResultMaxHeapReplaceWorstMaintainsOrdering(t *testing.T) {
	results := resultMaxHeap{
		{ID: 1, Distance: 0.5},
		{ID: 2, Distance: 0.5},
		{ID: 3, Distance: 0.1},
	}
	results.init()

	results.replaceWorst(Result{ID: 4, Distance: 0.2})

	got := results.sorted()
	want := []Result{
		{ID: 3, Distance: 0.1},
		{ID: 4, Distance: 0.2},
		{ID: 1, Distance: 0.5},
	}
	assertResults(t, got, want)
}

func TestResultHeapsPushMaintainOrdering(t *testing.T) {
	var candidates resultMinHeap
	var results resultMaxHeap
	for _, result := range []Result{
		{ID: 2, Distance: 0.5},
		{ID: 1, Distance: 0.5},
		{ID: 3, Distance: 0.1},
	} {
		candidates.push(result)
		results.push(result)
	}

	if got, want := candidates.pop(), (Result{ID: 3, Distance: 0.1}); got != want {
		t.Fatalf("min heap pop = %+v, want %+v", got, want)
	}
	if got, want := results.pop(), (Result{ID: 2, Distance: 0.5}); got != want {
		t.Fatalf("max heap pop = %+v, want %+v", got, want)
	}
}

func TestResultMaxHeapSortedReturnsPublicOrder(t *testing.T) {
	results := resultMaxHeap{
		{ID: 2, Distance: 0.5},
		{ID: 1, Distance: 0.5},
		{ID: 3, Distance: 0.1},
	}

	got := results.sorted()
	want := []Result{
		{ID: 3, Distance: 0.1},
		{ID: 1, Distance: 0.5},
		{ID: 2, Distance: 0.5},
	}
	assertResults(t, got, want)
}

func TestCandidateMaxHeapPopsWorstFirst(t *testing.T) {
	candidates := candidateMaxHeap{
		{id: 1, distance: 0.5},
		{id: 2, distance: 0.5},
		{id: 3, distance: 0.1},
	}
	candidates.init()

	got := candidates.pop()
	want := candidate{id: 2, distance: 0.5}
	if got != want {
		t.Fatalf("first pop = %+v, want worst candidate %+v", got, want)
	}
}

func TestCandidateMaxHeapReplaceWorstMaintainsOrdering(t *testing.T) {
	candidates := candidateMaxHeap{
		{id: 1, distance: 0.5},
		{id: 2, distance: 0.5},
		{id: 3, distance: 0.1},
	}
	candidates.init()

	candidates.replaceWorst(candidate{id: 4, distance: 0.2})

	got := candidates.sorted()
	want := []candidate{
		{id: 3, distance: 0.1},
		{id: 4, distance: 0.2},
		{id: 1, distance: 0.5},
	}
	assertHeapCandidateList(t, got, want)
}

func TestCandidateMaxHeapSortedReturnsConstructionOrder(t *testing.T) {
	candidates := candidateMaxHeap{
		{id: 2, distance: 0.5},
		{id: 1, distance: 0.5},
		{id: 3, distance: 0.1},
	}

	got := candidates.sorted()
	want := []candidate{
		{id: 3, distance: 0.1},
		{id: 1, distance: 0.5},
		{id: 2, distance: 0.5},
	}
	assertHeapCandidateList(t, got, want)
}

func assertHeapCandidateList(t *testing.T, got []candidate, want []candidate) {
	t.Helper()

	if len(got) != len(want) {
		t.Fatalf("len(candidates) = %d, want %d: %v", len(got), len(want), got)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("candidates[%d] = %+v, want %+v", i, got[i], want[i])
		}
	}
}

func TestExactTopKL2(t *testing.T) {
	vectors := []float32{
		0, 0,
		2, 0,
		1, 0,
	}

	got, err := ExactTopK(vectors, 2, MetricL2, []float32{0.9, 0}, 2)
	if err != nil {
		t.Fatalf("ExactTopK returned error: %v", err)
	}

	want := []Result{
		{ID: 2, Distance: 0.010000004},
		{ID: 0, Distance: 0.80999994},
	}
	assertResults(t, got, want)
}

func TestExactTopKTieBreaksByID(t *testing.T) {
	vectors := []float32{
		1, 0,
		-1, 0,
	}

	got, err := ExactTopK(vectors, 2, MetricL2, []float32{0, 0}, 2)
	if err != nil {
		t.Fatalf("ExactTopK returned error: %v", err)
	}

	want := []Result{
		{ID: 0, Distance: 1},
		{ID: 1, Distance: 1},
	}
	assertResults(t, got, want)
}

func TestExactTopKCosineNormalizesQuery(t *testing.T) {
	vectors, dim, err := FlattenVectors([][]float32{{1, 0}, {0, 1}}, 0, MetricCosine)
	if err != nil {
		t.Fatalf("FlattenVectors returned error: %v", err)
	}

	got, err := ExactTopK(vectors, dim, MetricCosine, []float32{10, 0}, 2)
	if err != nil {
		t.Fatalf("ExactTopK returned error: %v", err)
	}

	want := []Result{
		{ID: 0, Distance: 0},
		{ID: 1, Distance: 1},
	}
	assertResults(t, got, want)
}

func TestExactTopKRejectsInvalidInput(t *testing.T) {
	tests := []struct {
		name    string
		vectors []float32
		dim     int
		query   []float32
		k       int
	}{
		{name: "bad dim", vectors: []float32{1, 2}, dim: 0, query: []float32{1}, k: 1},
		{name: "unaligned", vectors: []float32{1, 2, 3}, dim: 2, query: []float32{1, 2}, k: 1},
		{name: "bad query dim", vectors: []float32{1, 2}, dim: 2, query: []float32{1}, k: 1},
		{name: "bad k", vectors: []float32{1, 2}, dim: 2, query: []float32{1, 2}, k: 0},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if _, err := ExactTopK(tt.vectors, tt.dim, MetricL2, tt.query, tt.k); err == nil {
				t.Fatal("ExactTopK returned nil error")
			}
		})
	}
}
