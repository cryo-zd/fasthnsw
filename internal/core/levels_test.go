package core

import (
	"reflect"
	"testing"
)

func TestAssignLevelsUsesSeed(t *testing.T) {
	left := assignLevels(512, 8, 1)
	right := assignLevels(512, 8, 2)
	if reflect.DeepEqual(left, right) {
		t.Fatal("assignLevels produced identical levels for different seeds")
	}
}
