// Only the offline portrait tests use these private, image-specific annotations.
import { readFileSync } from 'node:fs';
import assert from 'node:assert/strict';

export function portraitFixture() {
  return JSON.parse(readFileSync('.fixtures/portrait.json', 'utf8'));
}

export function stripCrops({ stripSize, panels }, width, height) {
  assert.deepEqual([width, height], stripSize, 'Unexpected source dimensions');
  return Object.fromEntries(
    ['front', 'angle', 'side'].map((name, i) => {
      const [x, y, size] = panels[i + 1];
      assert([x, y, size].every(Number.isInteger) && x >= 0 && y >= 0 && size > 0);
      assert(x + size <= width && y + size <= height, 'Crop exceeds source bounds');
      return [name, { x, y, size }];
    }),
  );
}
