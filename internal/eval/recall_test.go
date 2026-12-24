package eval

import "testing"

func TestRecallAtK(t *testing.T) {
	tests := []struct {
		name  string
		got   []int
		truth []int
		k     int
		want  float64
	}{
		{name: "partial", got: []int{1, 2, 3}, truth: []int{2, 4, 1}, k: 3, want: 2.0 / 3},
		{name: "short got", got: []int{1}, truth: []int{1, 2}, k: 3, want: 1.0 / 3},
		{name: "empty cutoff", got: nil, truth: nil, k: 0, want: 1},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := RecallAtK(tt.got, tt.truth, tt.k); got != tt.want {
				t.Fatalf("RecallAtK = %v, want %v", got, tt.want)
			}
		})
	}
}

func TestCountHitsAtK(t *testing.T) {
	hits, total := CountHitsAtK([]int{1, 4, 5}, []int{1, 2}, 4)
	if hits != 1 || total != 2 {
		t.Fatalf("CountHitsAtK = (%d, %d), want (1, 2)", hits, total)
	}
}
