package core

import "testing"

func TestBuildHNSWLayerCompletesWhenDegreeEqualsBound(t *testing.T) {
	flat, dim, err := FlattenVectors(lineVectors(3), 0, MetricL2)
	if err != nil {
		t.Fatalf("FlattenVectors returned error: %v", err)
	}

	got, err := buildHNSWLayer(1, []int{0, 1, 2}, flat, dim, Config{Metric: MetricL2}, 2)
	if err != nil {
		t.Fatalf("buildHNSWLayer returned error: %v", err)
	}
	for sourceID, neighbors := range got {
		if len(neighbors) != 2 {
			t.Fatalf("len(adjacency[%d]) = %d, want complete degree 2: %v", sourceID, len(neighbors), neighbors)
		}
	}
}

func TestBuildHNSWLayerUsesConstructionLocalVectorOrder(t *testing.T) {
	flat, dim, err := FlattenVectors([][]float32{
		{100},
		{0},
		{2},
	}, 0, MetricL2)
	if err != nil {
		t.Fatalf("FlattenVectors returned error: %v", err)
	}
	labels := []int{1, 2, 0}
	constructionVectors := copyLayoutVectors(labels, flat, dim)

	got, err := buildHNSWLayer(0, labels, constructionVectors, dim, Config{Metric: MetricL2}, 2)
	if err != nil {
		t.Fatalf("buildHNSWLayer returned error: %v", err)
	}

	assertAdjacency(t, got, [][]int{
		{1, 2},
		{0, 2},
		{1, 0},
	})
}

func TestFastHNSWOptKCNAConfigCopiesRefreshParameters(t *testing.T) {
	cfg := fastHNSWOptKCNAConfig(Config{Alpha: 90}, 12, 24, 6)

	if cfg.CandidateK != 12 {
		t.Fatalf("CandidateK = %d, want 12", cfg.CandidateK)
	}
	if cfg.SearchEf != 24 {
		t.Fatalf("SearchEf = %d, want 24", cfg.SearchEf)
	}
	if cfg.MaxDegree != 6 {
		t.Fatalf("MaxDegree = %d, want 6", cfg.MaxDegree)
	}
	if cfg.AlphaDegrees != 90 {
		t.Fatalf("AlphaDegrees = %v, want 90", cfg.AlphaDegrees)
	}
	if cfg.Workers != 0 {
		t.Fatalf("Workers = %d, want copied from zero config", cfg.Workers)
	}
}

func TestFinalHNSWLayerUsesRNGPruning(t *testing.T) {
	flat, dim, err := FlattenVectors([][]float32{
		{0, 0},
		{1, 0},
		{1, 1},
	}, 0, MetricL2)
	if err != nil {
		t.Fatalf("FlattenVectors returned error: %v", err)
	}
	candidates := [][]candidate{
		{{id: 1}, {id: 2}},
		nil,
		nil,
	}

	finalLayer, err := buildFinalHNSWLayer(candidates, 4, flat, dim, MetricL2, 1)
	if err != nil {
		t.Fatalf("buildFinalHNSWLayer returned error: %v", err)
	}
	alphaLayer, err := buildPrunedLayer(candidates, 4, alphaPruneMode(120), flat, dim, MetricL2, 1)
	if err != nil {
		t.Fatalf("buildPrunedLayer alpha returned error: %v", err)
	}

	assertAdjacency(t, [][]int{finalLayer[0]}, [][]int{{1}})
	assertAdjacency(t, [][]int{alphaLayer[0]}, [][]int{{1, 2}})
}

func TestFinalHNSWLayerDoesNotRepairWeakComponents(t *testing.T) {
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

	got, err := buildFinalHNSWLayer(candidates, 2, flat, dim, MetricL2, 1)
	if err != nil {
		t.Fatalf("buildFinalHNSWLayer returned error: %v", err)
	}

	assertAdjacency(t, got, [][]int{
		{1},
		{0},
		{3},
		{2},
	})
}
