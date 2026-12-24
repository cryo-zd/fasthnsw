package core

import (
	"reflect"
	"slices"
	"testing"
)

func TestBuildConstructionLayoutOrdersLabelsByDescendingLayer(t *testing.T) {
	levels := []int{0, 2, 1, 2, 0, 3}
	layout := buildConstructionLayout(levels, maxAssignedLayer(levels))

	assertIntSlice(t, layout.labels, []int{5, 1, 3, 2, 0, 4})
	assertIntSlice(t, layout.layerCounts, []int{6, 4, 3, 1})
}

func TestConstructionLayoutLayerPrefixesContainLayerNodeSets(t *testing.T) {
	levels := []int{1, 0, 3, 2, 1, 0, 2}
	layout := buildConstructionLayout(levels, maxAssignedLayer(levels))

	for layer := range layout.layerCounts {
		got := append([]int(nil), layout.labels[:layout.layerCounts[layer]]...)
		slices.Sort(got)
		want := nodesWithLevelAtLeast(levels, layer)
		assertIntSlice(t, got, want)
	}
}

func TestSelectEntryPointFromLayoutUsesExactTopLayer(t *testing.T) {
	levels := []int{0, 2, 1, 2, 0}
	layout := buildConstructionLayout(levels, maxAssignedLayer(levels))

	left := selectEntryPointFromLayout(layout, 2, 11)
	right := selectEntryPointFromLayout(layout, 2, 11)
	if left != right {
		t.Fatalf("entry points differ under fixed seed: %d vs %d", left, right)
	}
	if levels[left] != 2 {
		t.Fatalf("entry point level = %d, want top layer 2", levels[left])
	}
}
func assertIntSlice(t *testing.T, got []int, want []int) {
	t.Helper()
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("slice = %v, want %v", got, want)
	}
}

func nodesWithLevelAtLeast(levels []int, layer int) []int {
	nodes := make([]int, 0, len(levels))
	for id, assignedLayer := range levels {
		if assignedLayer >= layer {
			nodes = append(nodes, id)
		}
	}
	return nodes
}
