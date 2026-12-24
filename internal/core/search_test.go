package core

import "testing"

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
	vectors := [][]float32{{1, 0}, {-1, 0}}
	idx := newTestIndexWithGraph(t, MetricL2, vectors, [][][]int{completeLayer(len(vectors))}, 1, 0)

	got, err := idx.Search([]float32{0, 0}, 2, 2)
	if err != nil {
		t.Fatalf("Search returned error: %v", err)
	}
	assertResults(t, got, []Result{{ID: 0, Distance: 1}, {ID: 1, Distance: 1}})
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
	assertResults(t, got, []Result{{ID: 0, Distance: 0}})
}

func TestBoundedHeapsMaintainOrdering(t *testing.T) {
	var minHeap resultMinHeap
	var maxHeap resultMaxHeap
	for _, result := range []Result{
		{ID: 2, Distance: 0.5},
		{ID: 1, Distance: 0.5},
		{ID: 3, Distance: 0.1},
	} {
		minHeap.push(result)
		maxHeap.push(result)
	}
	if got, want := minHeap.pop(), (Result{ID: 3, Distance: 0.1}); got != want {
		t.Fatalf("min heap pop = %+v, want %+v", got, want)
	}
	maxHeap.replaceWorst(Result{ID: 4, Distance: 0.2})
	assertResults(t, maxHeap.sorted(), []Result{
		{ID: 3, Distance: 0.1},
		{ID: 4, Distance: 0.2},
		{ID: 1, Distance: 0.5},
	})

	var candidateHeap candidateMaxHeap
	for _, next := range []candidate{{id: 2, distance: 0.5}, {id: 1, distance: 0.5}, {id: 3, distance: 0.1}} {
		candidateHeap.push(next)
	}
	candidateHeap.replaceWorst(candidate{id: 4, distance: 0.2})
	assertCandidateList(t, candidateHeap.sorted(), []candidate{
		{id: 3, distance: 0.1},
		{id: 4, distance: 0.2},
		{id: 1, distance: 0.5},
	})
}

func TestExactTopK(t *testing.T) {
	vectors := []float32{0, 0, 2, 0, 1, 0}
	got, err := ExactTopK(vectors, 2, MetricL2, []float32{0.9, 0}, 2)
	if err != nil {
		t.Fatalf("ExactTopK returned error: %v", err)
	}
	assertResults(t, got, []Result{
		{ID: 2, Distance: 0.010000004},
		{ID: 0, Distance: 0.80999994},
	})

	tied := []float32{1, 0, -1, 0}
	got, err = ExactTopK(tied, 2, MetricL2, []float32{0, 0}, 2)
	if err != nil {
		t.Fatalf("ExactTopK tie returned error: %v", err)
	}
	assertResults(t, got, []Result{{ID: 0, Distance: 1}, {ID: 1, Distance: 1}})

	flat, dim, err := FlattenVectors([][]float32{{1, 0}, {0, 1}}, 0, MetricCosine)
	if err != nil {
		t.Fatalf("FlattenVectors returned error: %v", err)
	}
	got, err = ExactTopK(flat, dim, MetricCosine, []float32{10, 0}, 2)
	if err != nil {
		t.Fatalf("ExactTopK cosine returned error: %v", err)
	}
	assertResults(t, got, []Result{{ID: 0, Distance: 0}, {ID: 1, Distance: 1}})
}

func newTestIndexWithGraph(t *testing.T, metric Metric, vectors [][]float32, layers [][][]int, entryPoint int, maxLayer int) *Index {
	t.Helper()
	idx, err := New(Config{Metric: metric, Dim: len(vectors[0])})
	if err != nil {
		t.Fatalf("New returned error: %v", err)
	}
	if err := idx.Build(vectors); err != nil {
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
