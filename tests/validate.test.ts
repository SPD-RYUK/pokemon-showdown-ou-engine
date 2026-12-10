import { describe, expect, it } from 'vitest';
import { validateTeamFile, validateTeamText } from '../src/engine/validate.js';

describe('validateTeamText', () => {
  it('accepts a curated legal team and returns six parsed sets', () => {
    const result = validateTeamFile('data/teams/curated/offense.txt', 'gen9ou');

    expect(result.legal).toBe(true);
    expect(result.problems).toEqual([]);
    expect(result.team).toHaveLength(6);
    expect(result.packed).toContain('Great Tusk');
  });

  it('rejects the deliberately illegal fixture with every reason', () => {
    const result = validateTeamFile('data/teams/fixtures/illegal.txt', 'gen9ou');

    expect(result.legal).toBe(false);
    const reasons = result.problems.join('\n');
    expect(reasons).toMatch(/Mewtwo is tagged Uber/);
    expect(reasons).toMatch(/Great Tusk can't learn Roost/);
  });

  it('reports unparsable input instead of throwing', () => {
    const result = validateTeamText('this is not a team', 'gen9ou');

    expect(result.legal).toBe(false);
    expect(result.problems.length).toBeGreaterThan(0);
  });

  it('is deterministic: validating twice yields identical problems', () => {
    const a = validateTeamFile('data/teams/fixtures/illegal.txt', 'gen9ou');
    const b = validateTeamFile('data/teams/fixtures/illegal.txt', 'gen9ou');

    expect(b.problems).toEqual(a.problems);
  });
});
